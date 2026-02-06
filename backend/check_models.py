import os
import sys
from pathlib import Path
from dotenv import load_dotenv

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))
    from backend.config import ENV_PATH
else:
    from .config import ENV_PATH

load_dotenv(dotenv_path=ENV_PATH)

try:
    import google.generativeai as genai
except Exception as e:
    raise SystemExit("google-generativeai is not installed. Add it to requirements.txt to use this script.") from e

api_key = os.getenv("GOOGLE_API_KEY")
if not api_key:
    raise SystemExit("GOOGLE_API_KEY is missing. Set it in backend/.env to use this script.")

genai.configure(api_key=api_key)

print("Listing available models...")
try:
    for m in genai.list_models():
        if 'generateContent' in m.supported_generation_methods:
            print(f"- {m.name}")
except Exception as e:
    print(f"Error listing models: {e}")
