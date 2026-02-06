from __future__ import annotations

from datetime import date, datetime
from typing import List, Optional

from pydantic import BaseModel, Field, ConfigDict

class Medication(BaseModel):
    name: str
    dosage: Optional[str] = None
    frequency: Optional[str] = None
    duration: Optional[str] = None
    route: Optional[str] = None

class VitalSign(BaseModel):
    type: str
    value: str
    unit: Optional[str] = None

class SOAPNote(BaseModel):
    chief_complaint: str
    history_present_illness: str
    patient_reported_symptoms: List[str] = Field(default_factory=list)
    vital_signs: List[VitalSign] = Field(default_factory=list)
    physical_exam_findings: str
    differential_diagnoses: List[str] = Field(default_factory=list)
    primary_diagnosis: str
    icd_codes: List[str] = Field(default_factory=list)
    medications: List[Medication] = Field(default_factory=list)
    follow_up_instructions: str
    follow_up_timeframe: Optional[str] = None
    referrals: List[str] = Field(default_factory=list)


class TranscriptSegment(BaseModel):
    start: float
    end: float
    speaker: str
    text: str


class TranscriptResult(BaseModel):
    transcript: str
    segments: List[TranscriptSegment]


class AnalyzeResult(TranscriptResult):
    soap_note: Optional[SOAPNote] = None
    soap_error: Optional[str] = None


class PatientCreate(BaseModel):
    name: str
    mrn: Optional[str] = None
    dob: Optional[date] = None


class PatientOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    mrn: Optional[str] = None
    dob: Optional[date] = None
    created_at: datetime


class EncounterOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    patient: Optional[PatientOut] = None
    transcript: str
    segments: List[TranscriptSegment]
    soap_note: Optional[SOAPNote] = None
    soap_error: Optional[str] = None


class EncounterListItem(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    created_at: datetime
    patient_name: Optional[str] = None
    primary_diagnosis: Optional[str] = None
