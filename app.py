import os
import uuid
import json
from datetime import datetime

from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    flash
)

from werkzeug.utils import secure_filename

from PIL import Image

from utils import detect_fracture

#######################################################
# Flask App
#######################################################

app = Flask(__name__)

app.secret_key = "fracture-secret-key"

#######################################################
# Configuration
#######################################################

UPLOAD_FOLDER = "static/uploads"
PREDICTION_FOLDER = "static/predictions"

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["PREDICTION_FOLDER"] = PREDICTION_FOLDER
HISTORY = [] 

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PREDICTION_FOLDER, exist_ok=True)

#######################################################
# Load Training Metrics
#######################################################

with open("data/metrics.json", "r") as f:
    metrics = json.load(f)

#######################################################
# Load Training Gallery Automatically
#######################################################

training_images = []

training_folder = "static/training"

if os.path.exists(training_folder):

    for file in sorted(os.listdir(training_folder)):

        if file.endswith((".png", ".jpg", ".jpeg")):

            training_images.append(file)

#######################################################
# Helper
#######################################################


def allowed_file(filename):

    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


#######################################################
# Home
#######################################################
import json
from pathlib import Path

metrics_file = Path("data") / "metrics.json"

if metrics_file.exists():
    with open(metrics_file, "r", encoding="utf-8") as f:
        MODEL_INFO = json.load(f)
else:
    MODEL_INFO = {}

@app.route("/")

def index():

    return render_template(

        "index.html",

        metrics=metrics,
        model=MODEL_INFO,

        training_images=training_images

    )


#######################################################
# Upload
#######################################################
@app.route("/predict", methods=["POST"])
def predict():
    import uuid, time
    from datetime import datetime

    try:

        if "image" not in request.files:
            flash("Please choose an image.")
            return redirect(url_for("index"))

        file = request.files["image"]

        if file.filename == "":
            flash("Please choose an image.")
            return redirect(url_for("index"))
        run_id = str(uuid.uuid4())
        result = detect_fracture(file)
        result["filename"] = file.filename
        result["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M")

        # Optional: convert NumPy values
        result["summary"]["coverage"] = float(result["summary"]["coverage"])
        # result["statistics"]["coverage"] = float(result["statistics"]["coverage"])

        HISTORY.insert(0, result)
        return render_template(
            "result.html",
            result=result,
            model=MODEL_INFO,
        )

    except Exception as e:

        flash(str(e))

        return redirect(url_for("index"))
    
####################
@app.route("/history")
def history():
    return render_template("history.html", history=HISTORY)
@app.route("/history/clear")
def clear_history():
    HISTORY.clear()
    flash("Detection history cleared.")
    return redirect(url_for("history"))

@app.route("/result/<run_id>")
def result(run_id):
    print("Requested:", run_id)
    print("History size:", len(HISTORY))
    item = next((r for r in HISTORY if r["run_id"] == run_id), None)

    if item is None:
        abort(404)

    return render_template(
        "result.html",
        result=item,
        model=MODEL_INFO,
    )
#######################################################
# Run
#######################################################

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )