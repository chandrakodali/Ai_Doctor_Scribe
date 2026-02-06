from __future__ import annotations

import logging
import shutil
import threading
import uuid
from datetime import date
from pathlib import Path
from typing import Optional
import subprocess

from fastapi import FastAPI, File, HTTPException, UploadFile, Form, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

if __package__ in (None, ""):
    import sys
    from pathlib import Path as _Path

    sys.path.append(str(_Path(__file__).resolve().parents[1]))
    from backend import config
    from backend.audio import AudioProcessor
    from backend.extraction import extract_soap_note
    from backend.models import AnalyzeResult, TranscriptResult, TranscriptSegment, EncounterOut, EncounterListItem, PatientOut, SOAPNote
    from backend.db import get_db, init_db
    from backend.db_models import Patient, Encounter
else:
    from . import config
    from .audio import AudioProcessor
    from .extraction import extract_soap_note
    from .models import AnalyzeResult, TranscriptResult, TranscriptSegment, EncounterOut, EncounterListItem, PatientOut, SOAPNote
    from .db import get_db, init_db
    from .db_models import Patient, Encounter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="AI Doctor Scribe API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors_origins(),
    allow_origin_regex=config.cors_origin_regex(),
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _startup():
    init_db()

_audio_processor: Optional[AudioProcessor] = None
_audio_processor_error: Optional[str] = None
_audio_processor_lock = threading.Lock()


def get_audio_processor() -> AudioProcessor:
    global _audio_processor, _audio_processor_error

    if _audio_processor is not None:
        return _audio_processor

    if _audio_processor_error is not None:
        raise HTTPException(status_code=500, detail=_audio_processor_error)

    with _audio_processor_lock:
        if _audio_processor is not None:
            return _audio_processor

        try:
            _audio_processor = AudioProcessor()
            return _audio_processor
        except Exception as e:
            logger.exception("Failed to initialize AudioProcessor")
            _audio_processor_error = str(e)
            raise HTTPException(status_code=500, detail=_audio_processor_error)


def save_upload(file: UploadFile) -> Path:
    config.TEMP_UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    suffix = Path(file.filename or "").suffix or ".webm"
    temp_filename = f"temp_{uuid.uuid4().hex}{suffix}"
    temp_path = config.TEMP_UPLOAD_DIR / temp_filename

    with temp_path.open("wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    logger.info("File saved to %s", temp_path)
    return temp_path


def cleanup_temp_file(temp_path: Path) -> None:
    try:
        temp_path.unlink(missing_ok=True)
    except Exception:
        logger.warning("Failed to delete temp file %s", temp_path)


def ensure_wav(input_path: Path) -> Path:
    if input_path.suffix.lower() in {".wav", ".wave"}:
        return input_path

    output_path = input_path.with_suffix(".wav")
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(output_path),
    ]
    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="ffmpeg not found on PATH. Install ffmpeg to process audio files.")
    except subprocess.CalledProcessError as e:
        detail = e.stderr.strip().splitlines()[-1] if e.stderr else "ffmpeg failed to decode audio."
        raise HTTPException(status_code=400, detail=f"Failed to decode audio: {detail}")

    return output_path


@app.get("/")
def health_check():
    return {
        "status": "ok",
        "service": "AI Doctor Scribe",
        "audio_processor_ready": _audio_processor is not None,
        "audio_processor_error": _audio_processor_error,
    }


@app.post("/transcribe", response_model=TranscriptResult)
async def transcribe_consultation(file: UploadFile = File(...)):
    processor = get_audio_processor()
    temp_path = save_upload(file)

    try:
        wav_path = ensure_wav(temp_path)
        segments = processor.process_audio(str(wav_path))
        script_text = processor.format_as_script(segments)

        return TranscriptResult(
            transcript=script_text,
            segments=[TranscriptSegment(**s) for s in segments],
        )
    finally:
        cleanup_temp_file(temp_path)
        if "wav_path" in locals() and wav_path != temp_path:
            cleanup_temp_file(wav_path)


@app.post("/analyze", response_model=AnalyzeResult)
async def analyze_consultation(file: UploadFile = File(...)):
    """
    Receives an audio file, transcribes/diarizes it locally, and (optionally)
    extracts a structured SOAP note using the configured LLM.
    """
    processor = get_audio_processor()
    temp_path = save_upload(file)

    try:
        wav_path = ensure_wav(temp_path)
        segments = processor.process_audio(str(wav_path))
        script_text = processor.format_as_script(segments)
        logger.info("Transcript generated. Starting SOAP extraction...")

        result = AnalyzeResult(
            transcript=script_text,
            segments=[TranscriptSegment(**s) for s in segments],
        )

        try:
            result.soap_note = extract_soap_note(script_text)
        except Exception as e:
            logger.exception("SOAP extraction failed")
            result.soap_error = str(e)

        return result
    finally:
        cleanup_temp_file(temp_path)
        if "wav_path" in locals() and wav_path != temp_path:
            cleanup_temp_file(wav_path)


def _parse_date(value: Optional[str]) -> Optional[date]:
    if not value:
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid date format. Use YYYY-MM-DD.")


@app.post("/encounters", response_model=EncounterOut)
async def create_encounter(
    file: UploadFile = File(...),
    patient_id: Optional[str] = Form(None),
    patient_name: Optional[str] = Form(None),
    patient_mrn: Optional[str] = Form(None),
    patient_dob: Optional[str] = Form(None),
    db: Session = Depends(get_db),
):
    processor = get_audio_processor()
    if not patient_id and not patient_name:
        raise HTTPException(status_code=400, detail="patient_name or patient_id is required.")
    temp_path = save_upload(file)

    try:
        wav_path = ensure_wav(temp_path)
        segments = processor.process_audio(str(wav_path))
        script_text = processor.format_as_script(segments)
        logger.info("Transcript generated. Starting SOAP extraction...")

        soap_note = None
        soap_error = None
        try:
            soap_note = extract_soap_note(script_text)
        except Exception as e:
            logger.exception("SOAP extraction failed")
            soap_error = str(e)

        patient = None
        if patient_id:
            patient = db.get(Patient, patient_id)
            if not patient:
                raise HTTPException(status_code=404, detail="Patient not found.")
        elif patient_name:
            if patient_mrn:
                patient = (
                    db.query(Patient)
                    .filter(Patient.mrn == patient_mrn)
                    .first()
                )
            if not patient:
                patient = Patient(
                    name=patient_name,
                    mrn=patient_mrn or None,
                    dob=_parse_date(patient_dob),
                )
                db.add(patient)
                db.flush()

        encounter = Encounter(
            patient_id=patient.id if patient else None,
            transcript_text=script_text,
            transcript_segments=segments,
            soap_note=soap_note.model_dump() if soap_note else None,
            soap_error=soap_error,
            audio_filename=file.filename,
        )
        db.add(encounter)
        try:
            db.commit()
        except IntegrityError:
            db.rollback()
            raise HTTPException(status_code=400, detail="Patient MRN already exists.")
        db.refresh(encounter)

        return EncounterOut(
            id=encounter.id,
            created_at=encounter.created_at,
            patient=PatientOut.model_validate(patient) if patient else None,
            transcript=script_text,
            segments=[TranscriptSegment(**s) for s in segments],
            soap_note=soap_note,
            soap_error=soap_error,
        )
    finally:
        cleanup_temp_file(temp_path)
        if "wav_path" in locals() and wav_path != temp_path:
            cleanup_temp_file(wav_path)


@app.get("/encounters", response_model=list[EncounterListItem])
def list_encounters(db: Session = Depends(get_db)):
    encounters = (
        db.query(Encounter)
        .order_by(Encounter.created_at.desc())
        .limit(200)
        .all()
    )
    results: list[EncounterListItem] = []
    for enc in encounters:
        primary = None
        if isinstance(enc.soap_note, dict):
            primary = enc.soap_note.get("primary_diagnosis")
        results.append(
            EncounterListItem(
                id=enc.id,
                created_at=enc.created_at,
                patient_name=enc.patient.name if enc.patient else None,
                primary_diagnosis=primary,
            )
        )
    return results


@app.get("/encounters/{encounter_id}", response_model=EncounterOut)
def get_encounter(encounter_id: str, db: Session = Depends(get_db)):
    enc = db.get(Encounter, encounter_id)
    if not enc:
        raise HTTPException(status_code=404, detail="Encounter not found.")

    segments = enc.transcript_segments or []
    soap_note = None
    if isinstance(enc.soap_note, dict):
        soap_note = SOAPNote.model_validate(enc.soap_note)

    return EncounterOut(
        id=enc.id,
        created_at=enc.created_at,
        patient=PatientOut.model_validate(enc.patient) if enc.patient else None,
        transcript=enc.transcript_text or "",
        segments=[TranscriptSegment(**s) for s in segments],
        soap_note=soap_note,
        soap_error=enc.soap_error,
    )
