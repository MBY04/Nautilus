"""Paths and constants shared across the app."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOGO_PATH = ROOT / "images" / "NautilusLogoDesign.png"
MODELS_DIR = ROOT / "models"
BLAZEFACE_SHORT = MODELS_DIR / "blaze_face_short_range.tflite"
BLAZEFACE_FULL = MODELS_DIR / "blaze_face_full_range.tflite"

APP_NAME = "Nautilus"

# Sessions
SESSION_COOKIE = "nautilus_session"
SESSION_TTL_SECONDS = 7 * 24 * 3600

# Login throttling
MAX_FAILED_LOGINS = 5
LOCKOUT_SECONDS = 5 * 60

# Uploads
MAX_IMAGE_SIDE = 1600
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
IMAGE_TYPES = ["jpg", "jpeg", "png"]


def data_dir() -> Path:
    """Directory holding all runtime data (database, scans, face images).

    Resolved on every call so tests can point NAUTILUS_DATA_DIR elsewhere.
    """
    path = Path(os.environ.get("NAUTILUS_DATA_DIR") or ROOT / "data")
    path.mkdir(parents=True, exist_ok=True)
    return path


def db_path() -> Path:
    return data_dir() / "nautilus.db"


def scans_dir(user_id: int) -> Path:
    path = data_dir() / "scans" / str(int(user_id))
    path.mkdir(parents=True, exist_ok=True)
    return path


def faces_dir(user_id: int) -> Path:
    path = data_dir() / "faces" / str(int(user_id))
    path.mkdir(parents=True, exist_ok=True)
    return path
