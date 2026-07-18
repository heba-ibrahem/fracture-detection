import os
import cv2
import uuid
import time
import torch
import platform

from pathlib import Path
from datetime import datetime

from PIL import Image
from ultralytics import YOLO

from config import (
    MODEL_PATH,
    UPLOAD_FOLDER,
    PREDICTION_FOLDER,
    IMAGE_SIZE,
    CONFIDENCE_THRESHOLD,
    IOU_THRESHOLD,
    ALLOWED_EXTENSIONS
)

# ==========================================================
# Load Model (ONLY ONCE)
# ==========================================================

print("=" * 60)
print("Loading YOLO model...")
print("=" * 60)

MODEL = YOLO(str(MODEL_PATH))

print("Model loaded successfully.")
print("=" * 60)

# ==========================================================
# Device
# ==========================================================

DEVICE = "GPU" if torch.cuda.is_available() else "CPU"

GPU_NAME = (
    torch.cuda.get_device_name(0)
    if torch.cuda.is_available()
    else "CPU"
)

# ==========================================================
# Class Names
# ==========================================================

CLASS_NAMES = {
    0: "Elbow Fracture",
    1: "Humerus Fracture",
    2: "Finger Fracture",
    3: "Forearm Fracture",
    4: "Femur Fracture",
    5: "Normal",
    6: "Leg Fracture"
}

# ==========================================================
# Ensure folders exist
# ==========================================================

UPLOAD_FOLDER.mkdir(exist_ok=True)

PREDICTION_FOLDER.mkdir(exist_ok=True)


# ==========================================================
# Allowed file
# ==========================================================

def allowed_file(filename):

    return (
        "." in filename
        and
        filename.rsplit(".", 1)[1].lower()
        in ALLOWED_EXTENSIONS
    )


# ==========================================================
# Generate filename
# ==========================================================

def generate_filename(extension):

    return f"{uuid.uuid4().hex}.{extension}"


# ==========================================================
# Confidence → Risk
# ==========================================================

def confidence_to_risk(conf):

    if conf >= 95:
        return "Very High"

    elif conf >= 85:
        return "High"

    elif conf >= 70:
        return "Moderate"

    return "Low"


# ==========================================================
# Confidence Color
# ==========================================================

def confidence_color(conf):

    if conf >= 95:
        return "success"

    elif conf >= 85:
        return "primary"

    elif conf >= 70:
        return "warning"

    return "danger"


# ==========================================================
# Image Metadata
# ==========================================================

def image_metadata(path):

    img = Image.open(path)

    size = os.path.getsize(path)

    return {

        "filename": Path(path).name,

        "width": img.width,

        "height": img.height,

        "resolution": f"{img.width} × {img.height}",

        "mode": img.mode,

        "format": img.format,

        "size_kb": round(size / 1024, 2)

    }


# ==========================================================
# Clinical Recommendation
# ==========================================================

def build_clinical_recommendation(status, detections):

    if status == "No Fracture Detected":

        return (
            "No fracture was detected by the AI model. "
            "If pain or symptoms persist, additional imaging "
            "or specialist evaluation is recommended."
        )

    names = ", ".join(
        d["class_name"]
        for d in detections
    )

    return (
        f"The AI detected the following suspected fractures: "
        f"{names}. These findings should always be confirmed "
        "by a qualified orthopedic specialist before any "
        "clinical decision is made."
    )


# ==========================================================
# Model Information
# ==========================================================

def model_information(inference_ms):

    return {

        "name": "YOLO11n",

        "device": DEVICE,

        "gpu": GPU_NAME,

        "python": platform.python_version(),

        "torch": torch.__version__,

        "input_size": IMAGE_SIZE,

        "confidence_threshold": CONFIDENCE_THRESHOLD,

        "iou_threshold": IOU_THRESHOLD,

        "inference_time": round(inference_ms, 2)

    }
    # ==========================================================
# Detect Fracture
# ==========================================================

def detect_fracture(file):

    # ------------------------------------------------------
    # Validate file
    # ------------------------------------------------------

    if file is None:
        raise ValueError("No file received.")

    if file.filename == "":
        raise ValueError("No image selected.")

    if not allowed_file(file.filename):
        raise ValueError("Unsupported image format.")

    # ------------------------------------------------------
    # Save uploaded image
    # ------------------------------------------------------

    extension = file.filename.rsplit(".", 1)[1].lower()

    filename = generate_filename(extension)

    upload_path = UPLOAD_FOLDER / filename

    file.save(str(upload_path))

    # ------------------------------------------------------
    # Read image
    # ------------------------------------------------------

    image = cv2.imread(str(upload_path))

    if image is None:
        raise ValueError("Unable to read uploaded image.")

    # ------------------------------------------------------
    # Run YOLO
    # ------------------------------------------------------

    start_time = time.perf_counter()

    results = MODEL.predict(

        source=str(upload_path),

        imgsz=IMAGE_SIZE,

        conf=CONFIDENCE_THRESHOLD,

        iou=IOU_THRESHOLD,

        save=False,

        verbose=False

    )

    inference_ms = (time.perf_counter() - start_time) * 1000

    result = results[0]

    # ------------------------------------------------------
    # Draw prediction
    # ------------------------------------------------------

    predicted = result.plot()

    prediction_name = f"prediction_{filename}"

    prediction_path = PREDICTION_FOLDER / prediction_name

    cv2.imwrite(str(prediction_path), predicted)

    # ------------------------------------------------------
    # Image metadata
    # ------------------------------------------------------

    meta = image_metadata(upload_path)

    image_height, image_width = image.shape[:2]

    image_area = image_height * image_width

    # ------------------------------------------------------
    # Detection list
    # ------------------------------------------------------

    detections = []

    highest_confidence = 0.0

    total_box_area = 0

    # ------------------------------------------------------
    # No detections
    # ------------------------------------------------------

    if result.boxes is None or len(result.boxes) == 0:

        run_id = str(uuid.uuid4())

        summary = {
            "status": "No Fracture Detected",
            "badge": "success",
            "confidence": 0.0,
            "average_confidence": 0.0,
            "detections": 0,
            "coverage": 0.0,
            "primary_diagnosis": "No Fracture",
            "inference": round(inference_ms, 2)
        }

        detection_stats = {
            "total_boxes": 0,
            "highest_confidence": 0.0,
            "average_confidence": 0.0,
            "coverage": 0.0
        }

        return {
            "run_id": run_id,

            "summary": summary,

            "image": {
                **meta,
                "original_image": f"uploads/{filename}",
                "prediction_image": f"predictions/{prediction_name}"
            },

            "model": model_information(inference_ms),

            "statistics": detection_stats,

            "detections": [],

            "clinical": build_clinical_recommendation(
                "No Fracture Detected",
                []
            ),

            "generated_at": datetime.now().strftime(
                "%d %B %Y %H:%M:%S"
            )
        }
    # ------------------------------------------------------
    # Process every detected box
    # ------------------------------------------------------

    for box in result.boxes:

        cls = int(box.cls[0])

        confidence = float(box.conf[0]) * 100

        x1, y1, x2, y2 = (

            box.xyxy[0]

            .cpu()

            .numpy()

        )

        width = x2 - x1

        height = y2 - y1

        area = width * height

        total_box_area += area

        highest_confidence = max(

            highest_confidence,

            confidence

        )

        detections.append({

            "class_id": cls,

            "class_name": CLASS_NAMES.get(

                cls,

                "Unknown"

            ),

            "confidence": round(

                confidence,

                2

            ),

            "risk": confidence_to_risk(

                confidence

            ),

            "color": confidence_color(

                confidence

            ),

            "box": {

                "x1": round(float(x1), 1),

                "y1": round(float(y1), 1),

                "x2": round(float(x2), 1),

                "y2": round(float(y2), 1),

                "width": round(float(width), 1),

                "height": round(float(height), 1),

                "area": round(float(area), 1)

            }

        })
    # ------------------------------------------------------
    # Calculate Statistics
    # ------------------------------------------------------

    coverage = (total_box_area / image_area) * 100 if image_area > 0 else 0

    average_confidence = (
        sum(d["confidence"] for d in detections) / len(detections)
        if detections
        else 0
    )

    primary_detection = max(
        detections,
        key=lambda x: x["confidence"]
    )

    # ------------------------------------------------------
    # Summary
    # ------------------------------------------------------

    summary = {

        "status": "Fracture Detected",

        "badge": "danger",

        "confidence": round(highest_confidence, 2),

        "average_confidence": round(average_confidence, 2),

        "detections": len(detections),

        "coverage": round(coverage, 2),

        "primary_diagnosis": primary_detection["class_name"],

        "inference": round(inference_ms, 2)

    }

    # ------------------------------------------------------
    # Detection Statistics
    # ------------------------------------------------------

    detection_stats = {

        "total_boxes": len(detections),

        "highest_confidence": round(highest_confidence, 2),

        "average_confidence": round(average_confidence, 2),

        "coverage": round(coverage, 2)

    }

    # ------------------------------------------------------
    # Final Result
    # ------------------------------------------------------
    run_id = str(uuid.uuid4())
    result = {
        "run_id": run_id,
        "summary": summary,

        "image": {

            **meta,

            "original_image": f"uploads/{filename}",

            "prediction_image": f"predictions/{prediction_name}"

        },

        "model": model_information(inference_ms),

        "statistics": detection_stats,

        "detections": detections,

        "clinical": build_clinical_recommendation(

            "Fracture Detected",

            detections

        ),

        "generated_at": datetime.now().strftime(

            "%d %B %Y %H:%M:%S"

        )

    }

    return result
import json
import traceback

from pathlib import Path

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    flash,
    url_for
)

from config import (
    APP_NAME,
    SECRET_KEY,
    MAX_CONTENT_LENGTH,
    UPLOAD_FOLDER
)

from utils import detect_fracture

# ==========================================================
# Flask App
# ==========================================================

app = Flask(__name__)

app.config["SECRET_KEY"] = SECRET_KEY

app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH

app.config["UPLOAD_FOLDER"] = str(UPLOAD_FOLDER)

# ==========================================================
# Load Training Metrics
# ==========================================================

metrics_file = Path("data") / "metrics.json"

if metrics_file.exists():

    with open(metrics_file, "r", encoding="utf-8") as f:

        MODEL_INFO = json.load(f)

else:

    MODEL_INFO = {}

# ==========================================================
# Home
# ==========================================================

@app.route("/")
def index():

    return render_template(

        "index.html",

        app_name=APP_NAME,

        model=MODEL_INFO

    )


# ==========================================================
# Predict
# ==========================================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        if "image" not in request.files:

            flash("Please select an image.")

            return redirect(url_for("index"))

        file = request.files["image"]

        if file.filename == "":

            flash("Please select an image.")

            return redirect(url_for("index"))

        result = detect_fracture(file)

        return render_template(

            "result.html",

            app_name=APP_NAME,

            result=result,

            model=MODEL_INFO

        )

    except Exception as e:

        traceback.print_exc()

        flash(str(e))

        return redirect(url_for("index"))


# ==========================================================
# About
# ==========================================================

@app.route("/about")
def about():

    return render_template(

        "about.html",

        app_name=APP_NAME,

        model=MODEL_INFO

    )


# ==========================================================
# Health Check
# ==========================================================

@app.route("/health")
def health():

    return {

        "status": "ok",

        "application": APP_NAME,

        "model": MODEL_INFO.get("model", "Unknown")

    }


# ==========================================================
# Error Pages
# ==========================================================

@app.errorhandler(404)
def page_not_found(e):

    return render_template(

        "404.html"

    ), 404


@app.errorhandler(413)
def file_too_large(e):

    flash("Image is too large (maximum 16 MB).")

    return redirect(url_for("index"))


@app.errorhandler(500)
def server_error(e):

    traceback.print_exc()

    return render_template(

        "500.html"

    ), 500


# ==========================================================
# Main
# ==========================================================

if __name__ == "__main__":

    app.run(

        host="0.0.0.0",

        port=5000,

        debug=True

    )