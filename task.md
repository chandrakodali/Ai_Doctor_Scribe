# Task: AI Doctor Scribe - Phase 1 (Transcription & Diarization)

- [x] Stop servers (Backend & Frontend) <!-- id: 100 -->

- [x] Project Initialization
    - [x] Create Backend (FastAPI) structure <!-- id: 0 -->
    - [x] Create Frontend (React+Vite) structure <!-- id: 1 -->
    - [x] Setup virtual environment & dependencies <!-- id: 2 -->
- [ ] Audio Recording (Frontend)
    - [x] Implement AudioRecorder component (MediaRecorder API) <!-- id: 3 -->
    - [x] Visualizer for audio input <!-- id: 4 -->
- [x] Backend Audio Processing (Local)
    - [x] Install `faster-whisper` & `torch` <!-- id: 5 -->
    - [x] Install `pyannote.audio` (Requires HF Token) <!-- id: 6 -->
    - [x] Create `Transcriber` service (Whisper) <!-- id: 7 -->
    - [x] Create `Diarizer` service (Pyannote) <!-- id: 17 -->
    - [x] Implement Audio-Text Alignment Logic <!-- id: 18 -->
- [ ] Integration UI
    - [ ] Display real-time status (Uploading, Processing...) <!-- id: 8 -->
    - [ ] Render Transcript with Speaker Labels <!-- id: 9 -->
