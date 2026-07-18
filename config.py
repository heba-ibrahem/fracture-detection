from pathlib import Path

# =====================================================
# Project Paths
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

STATIC_FOLDER = BASE_DIR / "static"

UPLOAD_FOLDER = STATIC_FOLDER / "uploads"

PREDICTION_FOLDER = STATIC_FOLDER / "predictions"

TRAINING_FOLDER = STATIC_FOLDER / "training"


MODEL_PATH = BASE_DIR  / "best.pt"

# =====================================================
# Flask
# =====================================================

SECRET_KEY = "replace-with-your-secret-key"

MAX_CONTENT_LENGTH = 16 * 1024 * 1024  # 16 MB

# =====================================================
# YOLO
# =====================================================

IMAGE_SIZE = 640

CONFIDENCE_THRESHOLD = 0.25

IOU_THRESHOLD = 0.45

# =====================================================
# Allowed Extensions
# =====================================================

ALLOWED_EXTENSIONS = {
    "jpg",
    "jpeg",
    "png",
    "bmp"
}

# =====================================================
# Application
# =====================================================

APP_NAME = "AI Orthopedic Fracture Detection"

MODEL_NAME = "YOLO11n"

VERSION = "1.0"