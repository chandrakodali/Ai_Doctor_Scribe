# Project Plan: AI Doctor Scribe Assistant (Revised)

## Executive Summary
This project aims to build an AI-powered assistant that automates the documentation process for doctor-patient consultations. By "listening" to the conversation, the system will automatically transcribe, summarize, and structure medical data (prescriptions, diagnosis), replacing manual paper notes.

**Feasibility Verdict:** **Highly Feasible** (with adjusted scope).
We will proceed with a **Batch Processing MVP** to mitigate the complexity of real-time streaming, focusing on high-accuracy transcription and structured extraction.

---

### 3. Architecture (Zero-Cost / Local First)
- **Audio Pipeline (Local)**:
  - **Transcription**: `faster-whisper` (Local, CPU/GPU accelerated). High performance, zero cost.
  - **Diarization**: `pyannote.audio 3.1` (Local). State-of-the-art speaker separation. *Requires HuggingFace Token.*
- **LLM Processing (Cloud)**:
  - **Provider**: OpenAI (User specified "GPT-5" / 250k free tier).
  - **Orchestration**: LangChain.
- **Database**: 
  - **Engine**: PostgreSQL.
  - **Vector**: `pgvector` for RAG.
- **Backend**: FastAPI (Python).
- **Frontend**: React + Vite + TailwindCSS.

### 4. Data Flow
1. **Record**: Browser captures audio -> sends Blob to FastAPI.
2. **Process (Local)**:
   - Save temp file.
   - Run `faster-whisper` -> Get text + timestamps.
   - Run `pyannote.audio` -> Get speaker segments.
   - **Merge**: Align text with speakers to create a "Script".
3. **Extract (LLM)**: Send "Script" to OpenAI -> Receive JSON Schema (SOAP Note).
4. **Save**: Store structured data in Postgres.

### 5. Cost Estimation
- **Transcription**: $0.00 (Local Hardware).
- **Diarization**: $0.00 (Local Hardware).
- **LLM**: $0.00 (User's Free Tier).
- **Hosting**: Self-hosted / Local for MVP.
**Total**: $0.00/consultation.

---

## 2. Data Modeling (Pydantic)

We will use strict typing to ensure data quality.

```python
from typing import Literal, List, Optional
from pydantic import BaseModel, Field

class Medication(BaseModel):
    name: str
    dosage: str
    frequency: str  # e.g., "twice daily"
    duration: str  # e.g., "7 days"
    route: Literal["oral", "topical", "injection"]

class VitalSign(BaseModel):
    type: Literal["blood_pressure", "temperature", "heart_rate", "oxygen_saturation"]
    value: str
    unit: str

class SOAPNote(BaseModel):
    # Subjective
    chief_complaint: str
    history_present_illness: str
    patient_reported_symptoms: List[str]
    
    # Objective
    vital_signs: List[VitalSign]
    physical_exam_findings: str
    
    # Assessment
    differential_diagnoses: List[str]
    primary_diagnosis: str
    icd_codes: List[str] = Field(default=[], description="ICD-10 codes")
    
    # Plan
    medications: List[Medication]
    follow_up_instructions: str
    follow_up_timeframe: Optional[str]
    referrals: List[str] = Field(default=[])
```

---

## 3. Database Schema (PostgreSQL)

We need a robust schema to track encounters and versioned notes.

```sql
-- Patient table
CREATE TABLE patients (
    id UUID PRIMARY KEY,
    mrn VARCHAR(50) UNIQUE,  -- Medical Record Number
    name VARCHAR(255),
    dob DATE,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Encounters (each visit)
CREATE TABLE encounters (
    id UUID PRIMARY KEY,
    patient_id UUID REFERENCES patients(id),
    encounter_date TIMESTAMPTZ DEFAULT NOW(),
    provider_id UUID,
    audio_file_path TEXT,
    transcript_text TEXT,  -- Full raw transcript
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- SOAP Notes (versioned)
CREATE TABLE soap_notes (
    id UUID PRIMARY KEY,
    encounter_id UUID REFERENCES encounters(id),
    version INT DEFAULT 1,
    soap_data JSONB,  -- Stores the full SOAPNote Pydantic object
    embedding VECTOR(1536),  -- For RAG (History Retrieval)
    created_by UUID,
    created_at TIMESTAMPTZ DEFAULT NOW()
);

-- Audit log (HIPAA requirement)
CREATE TABLE audit_log (
    id UUID PRIMARY KEY,
    user_id UUID,
    action VARCHAR(50),
    table_name VARCHAR(50),
    record_id UUID,
    timestamp TIMESTAMPTZ DEFAULT NOW()
);
```

---

## 4. Implementation Roadmap

### Phase 1: Core Transcription (Weeks 1-2)
*Goal: Accurately capture text from audio.*
- [ ] Set up simple web recorder (Blob capture).
- [ ] Implement backend upload handler.
- [ ] Integrate **Whisper API** for transcription.
- [ ] Add basic Diarization (Pyannote or AssemblyAI).
- [ ] Display "Raw Transcript" with Speaker Labels in UI.

### Phase 2: Structured Extraction (Weeks 3-4)
*Goal: Turn text into data.*
- [ ] Implement the `SOAPNote` Pydantic model.
- [ ] Create LangChain extraction chain with few-shot medical examples.
- [ ] Build UI for Doctor to **review and edit** the generated SOAP note (Human-in-the-loop).

### Phase 3: Persistence & History (Weeks 5-6)
*Goal: Save and retrieve patient data.*
- [ ] Set up PostgreSQL + `pgvector`.
- [ ] Implement the SQL schema.
- [ ] Build "Patient List" and "Past Encounters" views.

### Phase 4: RAG & Safety (Weeks 7-8)
*Goal: Context awareness and safety.*
- [ ] **History RAG:** Retrieve past SOAP notes based on current symptoms.
- [ ] **Safety Layer:** Implement rule-based allergy checks (e.g., if `Amoxicillin` is prescribed + `Penicillin Allergy` in DB -> Warn).

### Phase 5: Polish & Deployment
- [ ] Generate PDF/Printable prescriptions.
- [ ] Add legal disclaimers.
- [ ] Deployment (Cloud with mock data for demo).

---

## 5. Critical Decisions

### Deployment
*   **Recommendation:** Cloud (Vercel/AWS) using **Mock Patient Data** only. We will clearly label this as a "Non-Clinical Prototype".

### LLM Strategy
*   **Dev:** GPT-4o-mini (Cost effective).
*   **Prod:** GPT-4o (Reasoning required for medical assessment).

### Processing Mode
*   **Decision:** **Batch Processing**. Real-time streaming is too error-prone for an MVP.

---

## 6. Detailed Technical Implementation

### A. Frontend Tech Stack
*   **Framework:** React + Vite
*   **Styling:** TailwindCSS
*   **State Management:** React Hook Form (for easy SOAP editing)
*   **Audio:** Browser `MediaRecorder` API (capturing `audio/webm` blobs)

### B. Backend Architecture
*   **Framework:** FastAPI (Python) - chosen for easy async handling and Pydantic integration.
*   **Services Structure:**
    *   `audio.py`: Handle upload & Whisper.
    *   `extraction.py`: LangChain SOAP generation.
    *   `safety.py`: Drug validation & interactions.

### C. Prompt Engineering (Few-Shot Strategy)
*Critical for medical accuracy.* The LangChain system prompt will include 3-5 variants of this structure:

```python
SOAP_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a medical documentation assistant.
    CRITICAL RULES:
    - Only extract explicitly stated info.
    - Mark uncertain medications for review.
    - Use standard abbreviations."""),
    
    ("human", """Example Transcript:
    Doctor: Temperature is 101.2. I'll prescribe azithromycin 500mg day 1, then 250mg.
    
    Expected Output:
    {
      "vital_signs": [{"type": "temperature", "value": "101.2", "unit": "F"}],
      "medications": [{
        "name": "azithromycin", 
        "dosage": "500mg day 1, then 250mg", 
        "frequency": "once daily", 
        "duration": "5 days",
        "route": "oral"
      }]
    }"""),
    # ... more examples ...
])
```

### D. Validation & Safety Layer
To prevent hallucinations (e.g., inventing drugs), we will add a validation step in Phase 2:
1.  **Fuzzy Matching:** Compare extracted drug names against the **RxNorm** database using `fuzzywuzzy`.
2.  **Confidence Score:** Flag any drug with <80% match confidence.
3.  **Interaction Check (Phase 4):** Use **RxNav API** (NIH) to check for interactions between prescribed drugs.

---

## 7. Cost Estimation (Per 100 Consultations)
*Assumes avg 15 min audio + GPT-4o usage.*

| Service | Rate | Cost per Consult | Cost per 100 |
| :--- | :--- | :--- | :--- |
| **Whisper API** | $0.006/min | $0.09 | $9.00 |
| **Diarization** | ~$0.025/min | ~$0.37 | $37.00 |
| **GPT-4o** | ~$0.08/consult | $0.08 | $8.00 |
| **Total** | | **~$0.54** | **~$54.00** |

*Note: Dev costs can be lowered significantly by using local Whisper or GPT-4o-mini.*

---

## 8. Go/No-Go Checklist
Before writing code, ensure:
- [ ] **Sample Data:** 5 realistic fake transcripts w/ expected output.
- [ ] **API Keys:** OpenAI, AssemblyAI (or Pyannote setup).
- [ ] **Data:** RxNorm drug list downloaded.
- [ ] **Legal:** "DEMO ONLY" Disclaimer added to UI.
 We will record the session and process it immediately after it ends.
