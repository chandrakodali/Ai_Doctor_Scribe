from __future__ import annotations

import uuid
from datetime import date

from sqlalchemy import Column, Date, DateTime, ForeignKey, JSON, String, Text
from sqlalchemy.orm import relationship
from sqlalchemy.sql import func

from .db import Base


class Patient(Base):
    __tablename__ = "patients"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    name = Column(String, nullable=False)
    mrn = Column(String, unique=True, nullable=True)
    dob = Column(Date, nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    encounters = relationship("Encounter", back_populates="patient")


class Encounter(Base):
    __tablename__ = "encounters"

    id = Column(String, primary_key=True, default=lambda: str(uuid.uuid4()))
    patient_id = Column(String, ForeignKey("patients.id"), nullable=True)
    created_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    transcript_text = Column(Text, nullable=True)
    transcript_segments = Column(JSON, nullable=True)
    soap_note = Column(JSON, nullable=True)
    soap_error = Column(Text, nullable=True)
    audio_filename = Column(String, nullable=True)

    patient = relationship("Patient", back_populates="encounters")
