from __future__ import annotations

import json
from pathlib import Path

from backend.config import BACKEND_DIR
from backend.extraction import extract_soap_note

# Ensure we have the transcript
transcript_path = BACKEND_DIR / "test_transcripts" / "transcript_1_bronchitis.txt"
if not transcript_path.exists():
    print(f"Error: {transcript_path} not found.")
    exit(1)

with transcript_path.open() as f:
    transcript = f.read()

print("Analyzing transcript...")
try:
    result = extract_soap_note(transcript)
    
    print("\n=== EXTRACTED SOAP NOTE ===")
    print(result.model_dump_json(indent=2))

    # Compare with expected if available
    expected_path = BACKEND_DIR / "test_transcripts" / "expected_1_bronchitis.json"
    if expected_path.exists():
        with expected_path.open() as f:
            expected = json.load(f)
        
        print("\n=== COMPARISON ===")
        print(f"Chief Complaint Match: {result.chief_complaint == expected['chief_complaint']}")
        print(f"Medications Count: {len(result.medications)} (expected: {len(expected['medications'])})")
except Exception as e:
    print(f"Error during extraction: {e}")
