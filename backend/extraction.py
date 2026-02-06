from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
import os
from dotenv import load_dotenv

from .config import ENV_PATH
from .models import SOAPNote

load_dotenv(dotenv_path=ENV_PATH)

# Initialize LLM (Back to OpenAI as requested)
llm = ChatOpenAI(
    model=os.getenv("OPENAI_MODEL", "gpt-5-mini"),
    api_key=os.getenv("OPENAI_API_KEY"),
    temperature=0
)

SOAP_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a medical documentation assistant. Extract structured data from doctor-patient transcripts.

CRITICAL RULES:
- Only extract information explicitly stated in the conversation
- If a medication name is unclear, include it but mark confidence as low
- Use standard medical abbreviations (e.g., "bpm" for beats per minute)
- If vital signs or exam findings are mentioned verbally, extract them
- Never infer or assume information not stated

Output must be valid JSON matching the SOAPNote schema."""),
    
    ("human", """Example Transcript:
Doctor: What brings you in?
Patient: I've had a cough for a week with yellow mucus.
Doctor: Temperature is 101.2 Fahrenheit. Heart rate 88. I'll prescribe azithromycin 500mg on day 1, then 250mg daily for 4 more days.

Expected Output:
{{
  "chief_complaint": "Cough with yellow sputum for 7 days",
  "history_present_illness": "Patient reports 7-day history of cough with purulent sputum",
  "patient_reported_symptoms": ["cough", "yellow mucus"],
  "vital_signs": [
    {{"type": "temperature", "value": "101.2", "unit": "°F"}},
    {{"type": "heart_rate", "value": "88", "unit": "bpm"}}
  ],
  "physical_exam_findings": "Not documented in transcript",
  "differential_diagnoses": [],
  "primary_diagnosis": "Suspected respiratory infection",
  "icd_codes": [],
  "medications": [
    {{
      "name": "azithromycin",
      "dosage": "500mg day 1, then 250mg",
      "frequency": "once daily",
      "duration": "5 days total",
      "route": "oral"
    }}
  ],
  "follow_up_instructions": "Not specified",
  "follow_up_timeframe": null,
  "referrals": []
}}"""),
    
    ("human", "Now extract from this transcript:\n\n{transcript}")
])

def extract_soap_note(transcript: str) -> SOAPNote:
    """Extract structured SOAP note from raw transcript."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is missing. Add it to backend/.env to enable SOAP extraction.")
    if "..." in api_key:
        raise RuntimeError("OPENAI_API_KEY looks like a placeholder. Replace it with a real key.")

    chain = SOAP_EXTRACTION_PROMPT | llm.with_structured_output(SOAPNote)
    result = chain.invoke({"transcript": transcript})
    return result
