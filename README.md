# AI Doctor Scribe (Local-First MVP)

Batch-process a recorded doctor/patient conversation:

1. **Frontend** records audio in the browser.
2. **Backend** transcribes (faster-whisper) + diarizes (pyannote) locally.
3. **Backend** optionally extracts a structured **SOAP note** via OpenAI (LangChain).

## Prereqs

- Python (virtualenv already lives in `backend/venv` in your original project)
- Node.js (frontend uses Vite)
- **ffmpeg** installed (required by Whisper/diarization for many audio formats)
- Chrome or Edge (MediaRecorder required; Safari is not supported)

## Backend

Environment (in `backend/.env`):

- `OPENAI_API_KEY=...`
- `HF_TOKEN=...` (Hugging Face token with access + terms accepted for pyannote models)
- Optional: `OPENAI_MODEL=gpt-5-mini`
- Optional: `CORS_ORIGINS=http://localhost:5173,http://127.0.0.1:5173`
- Optional: `CORS_ORIGIN_REGEX=http://(localhost|127\.0\.0\.1):\\d+`
- Optional: `TRANSCRIBE_BACKEND=auto` (auto uses Apple Silicon MPS if available)
- Optional: `WHISPER_MODEL=medium.en`
- Optional: `WHISPER_BEAM_SIZE=5`
- Optional: `WHISPER_LANGUAGE=en`
- Optional: `TRANSCRIBE_BACKEND=whisper.cpp` (use whisper.cpp + Metal)
- Optional: `WHISPER_CPP_PATH=whisper-cli`
- Optional: `WHISPER_CPP_MODEL=/path/to/ggml-medium.en.bin`
- Optional: `WHISPER_CPP_BEAM_SIZE=5`
- Optional: `DATABASE_URL=sqlite:////Users/koushik/Documents/ai-doctor-scribe/backend/app.db`
  - For Postgres, set `DATABASE_URL=postgresql+psycopg2://...` and install `psycopg2-binary`

Run (from project root):

```bash
backend/venv/bin/python -m uvicorn backend.main:app --reload --port 8000
```

Endpoints:

- `GET /` health + audio init status
- `POST /transcribe` → transcript + speaker-labeled segments
- `POST /analyze` → transcript + segments + `soap_note` (or `soap_error`)
- `POST /encounters` → analyze + persist to DB
- `GET /encounters` → list saved encounters
- `GET /encounters/{id}` → encounter detail

## Frontend

Run:

```bash
cd frontend
npm run dev
```

Optional env (frontend): `VITE_API_BASE_URL=http://127.0.0.1:8000`
