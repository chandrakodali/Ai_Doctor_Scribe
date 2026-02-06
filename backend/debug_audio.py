import os
import logging
import traceback

from dotenv import load_dotenv

from backend.config import ENV_PATH

load_dotenv(dotenv_path=ENV_PATH)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("debug_audio")

print("HF_TOKEN from env:", os.environ.get("HF_TOKEN"))
print("OPENAI_API_KEY from env:", os.environ.get("OPENAI_API_KEY"))

try:
    print("Importing AudioProcessor...")
    from backend.audio import AudioProcessor
    print("Initializing AudioProcessor...")
    processor = AudioProcessor()
    print("AudioProcessor initialized successfully!")
except Exception as e:
    print("\nXXX ERROR INITIALIZING AudioProcessor XXX")
    print(e)
    traceback.print_exc()
