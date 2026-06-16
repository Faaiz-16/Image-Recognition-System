"""
Module 8: End-to-End Integration Verification
-----------------------------------------------
Verifies the full pipeline without a browser:

    Dataset/Model files -> OpenCV -> TensorFlow -> Prediction API

Run (standalone ML test - no server needed):
    python verify_integration.py --ml-only

Run (full stack test - Flask server must be running):
    python app.py          # in another terminal
    python verify_integration.py
"""

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "image_classifier.h5")
LABELS_PATH = os.path.join(BASE_DIR, "model", "labels.txt")
SAMPLE_IMAGE = os.path.join(BASE_DIR, "static", "uploads", "test_sample.png")
DEFAULT_PORT = int(os.environ.get("PORT", 5001))
BASE_URL = f"http://127.0.0.1:{DEFAULT_PORT}"


def print_step(step_number, message):
    """Print a formatted test step."""
    print(f"\n[{step_number}] {message}")


def print_pass(message):
    """Print success message."""
    print(f"    PASS: {message}")


def print_fail(message):
    """Print failure message."""
    print(f"    FAIL: {message}")


def check_required_files():
    """Verify model, labels, and UI files exist."""
    print_step(1, "Checking required project files")

    required_files = [
        ("app.py", os.path.join(BASE_DIR, "app.py")),
        ("model/image_classifier.h5", MODEL_PATH),
        ("model/labels.txt", LABELS_PATH),
        ("model/predict.py", os.path.join(BASE_DIR, "model", "predict.py")),
        ("templates/index.html", os.path.join(BASE_DIR, "templates", "index.html")),
        ("static/css/style.css", os.path.join(BASE_DIR, "static", "css", "style.css")),
        ("static/js/script.js", os.path.join(BASE_DIR, "static", "js", "script.js")),
    ]

    all_ok = True
    for name, path in required_files:
        if os.path.exists(path):
            print_pass(f"{name} found")
        else:
            print_fail(f"{name} missing at {path}")
            all_ok = False

    return all_ok


def check_ml_pipeline():
    """Test OpenCV + TensorFlow prediction pipeline directly."""
    print_step(2, "Testing ML pipeline (OpenCV -> TensorFlow)")

    if not os.path.exists(SAMPLE_IMAGE):
        print("    Creating sample test image...")
        from model.predict import create_sample_test_image

        create_sample_test_image()

    from model.predict import run_prediction

    try:
        result = run_prediction(SAMPLE_IMAGE, verbose=True)
        print_pass(f"Predicted '{result['predicted_class']}' at {result['confidence']}%")
        return True
    except Exception as error:
        print_fail(str(error))
        return False


def http_get_json(url):
    """GET request returning parsed JSON."""
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read().decode("utf-8"))


def http_post_multipart(url, file_path):
    """POST image file as multipart form data."""
    import mimetypes

    filename = os.path.basename(file_path)
    mime_type = mimetypes.guess_type(file_path)[0] or "application/octet-stream"

    with open(file_path, "rb") as file_handle:
        file_data = file_handle.read()

    boundary = "----IntegrationTestBoundary"
    body = (
        f"--{boundary}\r\n"
        f"Content-Disposition: form-data; name=\"image\"; filename=\"{filename}\"\r\n"
        f"Content-Type: {mime_type}\r\n\r\n"
    ).encode("utf-8") + file_data + f"\r\n--{boundary}--\r\n".encode("utf-8")

    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )

    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read().decode("utf-8"))


def check_flask_server():
    """Test Flask routes: health, home page, predict API."""
    print_step(3, f"Testing Flask server at {BASE_URL}")

    try:
        health = http_get_json(f"{BASE_URL}/health")
        if health.get("status") in ("healthy", "degraded"):
            print_pass(f"Health check: {health.get('status')}")
        else:
            print_fail("Health check returned unexpected status")
            return False
    except urllib.error.URLError as error:
        print_fail(f"Cannot reach Flask server. Start with: python app.py ({error})")
        return False

    try:
        with urllib.request.urlopen(f"{BASE_URL}/", timeout=10) as response:
            html = response.read().decode("utf-8")
            if "Image Recognition System" in html and "predictBtn" in html:
                print_pass("Home page HTML loaded with UI elements")
            else:
                print_fail("Home page missing expected UI content")
                return False
    except urllib.error.URLError as error:
        print_fail(f"Home page request failed: {error}")
        return False

    if not os.path.exists(SAMPLE_IMAGE):
        from model.predict import create_sample_test_image

        create_sample_test_image()

    try:
        predict_data = http_post_multipart(f"{BASE_URL}/predict", SAMPLE_IMAGE)
        if predict_data.get("status") == "success":
            print_pass(
                f"API predict: {predict_data['predicted_class']} "
                f"({predict_data['confidence']}%)"
            )
            return True
        print_fail(predict_data.get("message", "Predict API failed"))
        return False
    except urllib.error.URLError as error:
        print_fail(f"Predict API request failed: {error}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Verify Image Recognition System integration")
    parser.add_argument(
        "--ml-only",
        action="store_true",
        help="Only test ML pipeline (no Flask server required)",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("MODULE 8: END-TO-END INTEGRATION VERIFICATION")
    print("=" * 60)

    results = []

    results.append(check_required_files())
    results.append(check_ml_pipeline())

    if not args.ml_only:
        results.append(check_flask_server())
    else:
        print_step(3, "Skipping Flask tests (--ml-only mode)")

    print("\n" + "=" * 60)
    if all(results):
        print("ALL INTEGRATION CHECKS PASSED")
        print("=" * 60)
        sys.exit(0)

    print("SOME INTEGRATION CHECKS FAILED")
    print("=" * 60)
    sys.exit(1)


if __name__ == "__main__":
    main()
