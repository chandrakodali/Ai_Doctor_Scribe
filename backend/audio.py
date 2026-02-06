import os
import re
import shutil
import subprocess
import tempfile
import torch
import logging
from typing import Callable, List, Dict, Any, Optional

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def register_torch_safe_globals() -> None:
    # Fix for Torch 2.8.0+ WeightsUnpickler error check
    try:
        from pyannote.audio.core.task import Specifications, Problem, Resolution

        torch.serialization.add_safe_globals([torch.torch_version.TorchVersion, Specifications, Problem, Resolution])
    except Exception as e:
        logger.warning("Could not register safe globals: %s", e)



class AudioProcessor:
    def __init__(self):
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg to process audio files.")

        hf_token = os.getenv("HF_TOKEN")
        if not hf_token:
            raise RuntimeError("HF_TOKEN is missing. Add it to backend/.env (Hugging Face access token).")
        if "..." in hf_token:
            raise RuntimeError("HF_TOKEN looks like a placeholder. Replace it with a real Hugging Face token.")

        register_torch_safe_globals()

        self.whisper_model_name = os.getenv("WHISPER_MODEL", "medium.en")
        self.whisper_beam_size = int(os.getenv("WHISPER_BEAM_SIZE", "5"))
        self.whisper_language = os.getenv("WHISPER_LANGUAGE", "en")
        self.transcribe_backend = os.getenv("TRANSCRIBE_BACKEND", "auto").lower()
        self.whisper_cpp_path = os.getenv("WHISPER_CPP_PATH", "whisper-cli")
        self.whisper_cpp_model = os.getenv("WHISPER_CPP_MODEL")
        self._whisper_cpp_available = bool(shutil.which(self.whisper_cpp_path))
        self._transcribe_fn: Callable[[str], List[Dict[str, Any]]] = self._init_transcriber()

        # Import heavy deps lazily so the API server can start fast.
        from pyannote.audio import Pipeline

        logger.info("Loading Pyannote Pipeline...")
        diarization_model = os.getenv("PYANNOTE_DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")
        try:
            pipeline = Pipeline.from_pretrained(diarization_model, use_auth_token=hf_token)
        except Exception as e:
            raise RuntimeError(
                "Failed to load Pyannote Pipeline. "
                "Ensure you have accepted the model terms on Hugging Face and that HF_TOKEN is valid. "
                f"(model={diarization_model})"
            ) from e

        diarization_device = os.getenv("PYANNOTE_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        if diarization_device == "mps":
            diarization_device = "cpu"
        self.diarization_pipeline = pipeline.to(torch.device(diarization_device))

    def _init_transcriber(self) -> Callable[[str], List[Dict[str, Any]]]:
        if self.transcribe_backend in ("whisper.cpp", "whisper-cpp", "whispercpp"):
            return self._init_whisper_cpp()

        if self.transcribe_backend == "auto":
            if self.whisper_cpp_model and self._whisper_cpp_available:
                return self._init_whisper_cpp()

        # Prefer Apple Silicon MPS when available for accuracy + speed.
        if self.transcribe_backend in ("auto", "whisper", "openai-whisper", "pytorch"):
            if self.transcribe_backend != "auto" or torch.backends.mps.is_available():
                return self._init_openai_whisper()

        if self.transcribe_backend in ("auto", "faster-whisper", "faster"):
            return self._init_faster_whisper()

        raise RuntimeError(f"Unknown TRANSCRIBE_BACKEND '{self.transcribe_backend}'.")

    def _init_openai_whisper(self) -> Callable[[str], List[Dict[str, Any]]]:
        try:
            import whisper
        except Exception as e:
            raise RuntimeError("openai-whisper is not installed. Add it to requirements.txt.") from e

        device = os.getenv("WHISPER_DEVICE")
        if not device:
            if torch.backends.mps.is_available():
                device = "mps"
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"

        if device == "mps":
            os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

        logger.info(f"Loading OpenAI Whisper '{self.whisper_model_name}' on {device}...")
        self._whisper_model = whisper.load_model(self.whisper_model_name, device=device)
        return self._transcribe_openai_whisper

    def _init_faster_whisper(self) -> Callable[[str], List[Dict[str, Any]]]:
        from faster_whisper import WhisperModel

        device = os.getenv("FASTER_WHISPER_DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu")
        compute_type = os.getenv("FASTER_WHISPER_COMPUTE_TYPE") or ("float16" if device == "cuda" else "int8")

        logger.info(f"Loading Faster-Whisper '{self.whisper_model_name}' on {device}...")
        self.transcriber = WhisperModel(self.whisper_model_name, device=device, compute_type=compute_type)
        return self._transcribe_faster_whisper

    def _init_whisper_cpp(self) -> Callable[[str], List[Dict[str, Any]]]:
        if not self._whisper_cpp_available:
            raise RuntimeError(
                f"whisper.cpp CLI not found. Set WHISPER_CPP_PATH or add '{self.whisper_cpp_path}' to PATH."
            )
        if not self.whisper_cpp_model:
            raise RuntimeError("WHISPER_CPP_MODEL is missing. Set it to a ggml model path (e.g., ggml-medium.en.bin).")

        logger.info("Using whisper.cpp at %s", self.whisper_cpp_path)
        logger.info("Using whisper.cpp model %s", self.whisper_cpp_model)
        return self._transcribe_whisper_cpp

    def transcribe(self, audio_path: str):
        """Transcribe audio using faster-whisper."""
        return self._transcribe_fn(audio_path)

    def _transcribe_faster_whisper(self, audio_path: str):
        logger.info(f"Transcribing {audio_path} with faster-whisper...")
        segments, _ = self.transcriber.transcribe(audio_path, beam_size=self.whisper_beam_size, language=self.whisper_language)

        result_segments = []
        for segment in segments:
            result_segments.append({
                "start": segment.start,
                "end": segment.end,
                "text": segment.text
            })
        return result_segments

    def _transcribe_openai_whisper(self, audio_path: str):
        logger.info(f"Transcribing {audio_path} with openai-whisper...")
        result = self._whisper_model.transcribe(
            audio_path,
            beam_size=self.whisper_beam_size,
            language=self.whisper_language,
        )
        segments = result.get("segments", [])
        return [
            {"start": s["start"], "end": s["end"], "text": s["text"]}
            for s in segments
        ]

    def _transcribe_whisper_cpp(self, audio_path: str):
        logger.info(f"Transcribing {audio_path} with whisper.cpp...")
        with tempfile.TemporaryDirectory() as tmpdir:
            output_base = os.path.join(tmpdir, "whisper")
            cmd = [
                self.whisper_cpp_path,
                "-m",
                self.whisper_cpp_model,
                "-f",
                audio_path,
                "-l",
                self.whisper_language,
                "-of",
                output_base,
                "-osrt",
            ]

            beam_size = os.getenv("WHISPER_CPP_BEAM_SIZE")
            best_of = os.getenv("WHISPER_CPP_BEST_OF")
            if beam_size:
                cmd.extend(["-bs", beam_size])
            if best_of:
                cmd.extend(["-bo", best_of])

            try:
                subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            except FileNotFoundError:
                raise RuntimeError(
                    f"whisper.cpp CLI not found at '{self.whisper_cpp_path}'. Set WHISPER_CPP_PATH correctly."
                )
            except subprocess.CalledProcessError as e:
                detail = e.stderr.strip().splitlines()[-1] if e.stderr else "whisper.cpp failed."
                raise RuntimeError(f"whisper.cpp failed: {detail}")

            srt_path = output_base + ".srt"
            if not os.path.exists(srt_path):
                raise RuntimeError("whisper.cpp did not produce an .srt file.")

            with open(srt_path, "r", encoding="utf-8") as f:
                srt_text = f.read()

        return self._parse_srt_segments(srt_text)

    def _parse_srt_segments(self, srt_text: str) -> List[Dict[str, Any]]:
        blocks = re.split(r"\n\s*\n", srt_text.strip(), flags=re.MULTILINE)
        segments: List[Dict[str, Any]] = []
        for block in blocks:
            lines = [line.strip() for line in block.splitlines() if line.strip()]
            if len(lines) < 2:
                continue
            time_line = lines[1] if lines[0].isdigit() else lines[0]
            text_lines = lines[2:] if lines[0].isdigit() else lines[1:]

            match = re.match(r"(\d{2}:\d{2}:\d{2}[,.]\d{3})\s+-->\s+(\d{2}:\d{2}:\d{2}[,.]\d{3})", time_line)
            if not match:
                continue

            start = self._parse_srt_timestamp(match.group(1))
            end = self._parse_srt_timestamp(match.group(2))
            text = " ".join(text_lines).strip()
            if text:
                segments.append({"start": start, "end": end, "text": text})
        return segments

    def _parse_srt_timestamp(self, ts: str) -> float:
        ts = ts.replace(",", ".")
        hh, mm, rest = ts.split(":")
        ss, ms = rest.split(".")
        return int(hh) * 3600 + int(mm) * 60 + int(ss) + int(ms) / 1000.0

    def diarize(self, audio_path: str):
        """Diarize audio using pyannote.audio."""
        logger.info(f"Diarizing {audio_path}...")
        diarization = self.diarization_pipeline(audio_path)
        
        # Format: list of (start, end, speaker)
        speaker_segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            speaker_segments.append({
                "start": turn.start,
                "end": turn.end,
                "speaker": speaker
            })
        return speaker_segments

    def process_audio(self, audio_path: str):
        """Full pipeline: Transcribe + Diarize + Align."""
        
        # 1. Transcribe
        transcript_segments = self.transcribe(audio_path)
        
        # 2. Diarize
        speaker_segments = self.diarize(audio_path)
        
        # 3. Align (Simple overlap matching)
        final_transcript = []
        
        for t_seg in transcript_segments:
            # Find speaker with max overlap for this text segment
            t_start, t_end = t_seg["start"], t_seg["end"]
            
            best_speaker = "UNKNOWN"
            max_overlap = 0
            
            for s_seg in speaker_segments:
                s_start, s_end = s_seg["start"], s_seg["end"]
                
                # Calculate overlap
                overlap_start = max(t_start, s_start)
                overlap_end = min(t_end, s_end)
                overlap = max(0, overlap_end - overlap_start)
                
                if overlap > max_overlap:
                    max_overlap = overlap
                    best_speaker = s_seg["speaker"]
            
            final_transcript.append({
                "start": t_start,
                "end": t_end,
                "speaker": best_speaker,
                "text": t_seg["text"].strip()
            })
            
        return final_transcript

    def format_as_script(self, processed_transcript):
        """Convert processed segments into a readable script format."""
        lines = []
        current_speaker = None
        current_text = []
        
        for segment in processed_transcript:
            speaker = segment["speaker"]
            text = segment["text"]
            
            if speaker != current_speaker:
                if current_speaker:
                    lines.append(f"{current_speaker}: {' '.join(current_text)}")
                current_speaker = speaker
                current_text = [text]
            else:
                current_text.append(text)
        
        # Append last line
        if current_speaker:
            lines.append(f"{current_speaker}: {' '.join(current_text)}")
            
        return "\n".join(lines)

# Singleton instance for simple import
# processor = AudioProcessor() (Instantiate lazily to avoid heavy load on import)
