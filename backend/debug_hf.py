from huggingface_hub import whoami, hf_hub_download
import os
from dotenv import load_dotenv

from backend.config import ENV_PATH

load_dotenv(dotenv_path=ENV_PATH)

token = os.getenv("HF_TOKEN")
print(f"Testing token: {token[:5]}...")

try:
    user_info = whoami(token=token)
    print("✅ Token is valid!")
    print(f"User: {user_info['name']}")
    print(f"Org memberships: {user_info.get('orgs', [])}")
except Exception as e:
    print("❌ Token seems invalid or request failed.")
    print(e)
    exit(1)

print("\nAttempting to check access to pyannote/segmentation-3.0...")
try:
    # Try to fetch config.yaml which is small
    path = hf_hub_download(repo_id="pyannote/segmentation-3.0", filename="config.yaml", use_auth_token=token)
    print(f"✅ Successfully accessed pyannote/segmentation-3.0. Path: {path}")
except Exception as e:
    print("❌ Failed to access pyannote/segmentation-3.0")
    print(e)

print("\nAttempting to check access to pyannote/speaker-diarization-3.1...")
try:
    path = hf_hub_download(repo_id="pyannote/speaker-diarization-3.1", filename="config.yaml", use_auth_token=token)
    print(f"✅ Successfully accessed pyannote/speaker-diarization-3.1. Path: {path}")
except Exception as e:
    print("❌ Failed to access pyannote/speaker-diarization-3.1")
    print(e)
