"""
Image Recognition System - Flask Application (Modules 6-8)
----------------------------------------------------------
Full-stack web app: Frontend -> Flask -> OpenCV -> TensorFlow -> Prediction

Routes:
    GET  /          - Web UI (index.html)
    GET  /health    - Integration health check
    POST /upload    - Upload an image file
    POST /predict   - Run prediction on uploaded image

Run:
    cd Image_Recognition_System
    source venv/bin/activate
    python app.py
"""

import os
import socket
import traceback
from datetime import datetime

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from model.predict import (
    ALLOWED_EXTENSIONS,
    is_valid_image_file,
    load_labels,
    load_trained_model,
    run_prediction,
)

# ---------------------------------------------------------------------------
# Flask App Configuration
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MAX_FILE_SIZE_MB = 16

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE_MB * 1024 * 1024

# Global variables for model (loaded once at startup)
ml_model = None
class_labels = None


def allowed_file(filename):
    """
    Check if uploaded filename has an allowed image extension.

    Args:
        filename: name of uploaded file

    Returns:
        True if extension is allowed, else False
    """
    if not filename or "." not in filename:
        return False

    extension = filename.rsplit(".", 1)[1].lower()
    return f".{extension}" in ALLOWED_EXTENSIONS


def init_ml_model():
    """
    Load trained model and labels once when the server starts.
    Avoids reloading the model on every prediction request.
    """
    global ml_model, class_labels

    print("Initializing ML model...")
    ml_model = load_trained_model()
    class_labels = load_labels()
    print("ML model ready for predictions.")


def get_server_port(default_port=5001, max_attempts=10):
    """
    Find an available port for Flask.

    If PORT is set in the environment, use that port only.
    Otherwise, try default_port and increment until a free port is found.
    """
    if "PORT" in os.environ:
        return int(os.environ["PORT"])

    for port in range(default_port, default_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue

    raise RuntimeError(
        f"Ports {default_port}-{default_port + max_attempts - 1} are all in use. "
        "Stop other Flask processes or set PORT to a free port."
    )


def save_uploaded_file(file_storage):
    """
    Save uploaded file to static/uploads/ with a unique name.

    Args:
        file_storage: Flask request.files object

    Returns:
        Tuple (saved_filename, full_file_path)
    """
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    original_name = secure_filename(file_storage.filename)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    saved_filename = f"{timestamp}_{original_name}"
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], saved_filename)

    file_storage.save(file_path)

    return saved_filename, file_path


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/", methods=["GET"])
def home():
    """
    Home route - displays the main web page with upload and prediction UI.
    """
    return render_template(
        "index.html",
        class_labels=class_labels or [],
    )


@app.route("/health", methods=["GET"])
def health_check():
    """
    Integration health check - verifies all system layers are ready.

    Used in Module 8 to confirm:
        Flask server, model file, labels file, and upload folder exist.
    """
    model_exists = os.path.exists(os.path.join(MODEL_DIR, "image_classifier.h5"))
    labels_exists = os.path.exists(os.path.join(MODEL_DIR, "labels.txt"))
    upload_ready = os.path.isdir(app.config["UPLOAD_FOLDER"])

    status = "healthy" if (ml_model and class_labels and model_exists and labels_exists) else "degraded"

    return jsonify(
        {
            "status": status,
            "message": "Image Recognition System integration check",
            "layers": {
                "flask_server": True,
                "tensorflow_model_loaded": ml_model is not None,
                "labels_loaded": class_labels is not None,
                "model_file_exists": model_exists,
                "labels_file_exists": labels_exists,
                "upload_folder_ready": upload_ready,
            },
            "supported_classes": class_labels or [],
        }
    )


@app.route("/upload", methods=["POST"])
def upload_image():
    """
    Upload image route - saves user image to static/uploads/.

    Expected form data:
        image: file (jpg, png, jpeg, bmp, webp)

    Returns:
        JSON with saved filename and file path
    """
    # Check if file is present in request
    if "image" not in request.files:
        return jsonify({"status": "error", "message": "No image file provided."}), 400

    file = request.files["image"]

    # Check if user selected a file
    if file.filename == "":
        return jsonify({"status": "error", "message": "No file selected."}), 400

    # Validate file extension
    if not allowed_file(file.filename):
        return jsonify(
            {
                "status": "error",
                "message": "Invalid file type. Allowed: jpg, jpeg, png, bmp, webp.",
            }
        ), 400

    try:
        saved_filename, file_path = save_uploaded_file(file)

        return jsonify(
            {
                "status": "success",
                "message": "Image uploaded successfully.",
                "filename": saved_filename,
                "file_path": file_path,
            }
        )

    except Exception as error:
        return jsonify(
            {
                "status": "error",
                "message": "Failed to upload image.",
                "details": str(error),
            }
        ), 500


@app.route("/predict", methods=["POST"])
def predict_image():
    """
    Prediction route - runs ML model on uploaded image.

    Accepts:
        Option 1: multipart form with 'image' file (upload + predict)
        Option 2: form/json field 'filename' (predict previously uploaded file)

    Returns:
        JSON with predicted class and confidence percentage
    """
    file_path = None
    saved_filename = None

    try:
        # Option 1: image uploaded directly in this request
        if "image" in request.files and request.files["image"].filename != "":
            file = request.files["image"]

            if not allowed_file(file.filename):
                return jsonify(
                    {
                        "status": "error",
                        "message": "Invalid file type. Allowed: jpg, jpeg, png, bmp, webp.",
                    }
                ), 400

            saved_filename, file_path = save_uploaded_file(file)

        # Option 2: use filename from previous /upload request
        elif request.form.get("filename") or (request.is_json and request.json.get("filename")):
            saved_filename = request.form.get("filename") or request.json.get("filename")
            file_path = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(saved_filename))

            if not os.path.exists(file_path):
                return jsonify(
                    {
                        "status": "error",
                        "message": f"Uploaded file not found: {saved_filename}",
                    }
                ), 404

        else:
            return jsonify(
                {
                    "status": "error",
                    "message": "Provide an image file or a valid uploaded filename.",
                }
            ), 400

        # Run prediction using Module 5 pipeline
        result = run_prediction(
            image_path=file_path,
            model=ml_model,
            labels=class_labels,
        )

        return jsonify(
            {
                "status": "success",
                "message": "Prediction completed successfully.",
                "filename": saved_filename,
                "predicted_class": result["predicted_class"],
                "confidence": result["confidence"],
                "class_index": result["class_index"],
                "top_predictions": result["all_predictions"][:3],
            }
        )

    except ValueError as error:
        return jsonify({"status": "error", "message": str(error)}), 400

    except FileNotFoundError as error:
        return jsonify({"status": "error", "message": str(error)}), 404

    except Exception as error:
        traceback.print_exc()
        return jsonify(
            {
                "status": "error",
                "message": "Prediction failed.",
                "details": str(error),
            }
        ), 500


# ---------------------------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(error):
    """Handle page not found errors."""
    return jsonify({"status": "error", "message": "Route not found."}), 404


@app.errorhandler(405)
def method_not_allowed(error):
    """Handle wrong HTTP method errors."""
    return jsonify({"status": "error", "message": "Method not allowed for this route."}), 405


@app.errorhandler(RequestEntityTooLarge)
def file_too_large(error):
    """Handle file larger than MAX_CONTENT_LENGTH."""
    return jsonify(
        {
            "status": "error",
            "message": f"File too large. Maximum size is {MAX_FILE_SIZE_MB} MB.",
        }
    ), 413


@app.errorhandler(500)
def internal_error(error):
    """Handle internal server errors."""
    return jsonify({"status": "error", "message": "Internal server error."}), 500


# ---------------------------------------------------------------------------
# Run Server
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 60)
    print("IMAGE RECOGNITION SYSTEM - FULL STACK APP (Module 8)")
    print("=" * 60)

    # Load ML model before starting server
    init_ml_model()

    # Port 5001 avoids conflict with macOS AirPlay Receiver (uses port 5000)
    preferred_port = 5001
    port = get_server_port(preferred_port)

    if port != preferred_port:
        print(f"Note: Port {preferred_port} is in use. Using port {port} instead.")

    print(f"Starting Flask server at http://127.0.0.1:{port}")
    print("Press CTRL+C to stop.")
    print("=" * 60)

    app.run(debug=True, host="127.0.0.1", port=port)
