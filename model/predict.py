"""
Module 5: Image Prediction System
---------------------------------
Loads the trained CNN model and predicts the class of an uploaded image.

Features:
    1. Load image_classifier.h5
    2. Load labels.txt
    3. Read image with OpenCV
    4. Preprocess (resize, normalize)
    5. Predict class + confidence score

Run:
    cd Image_Recognition_System
    source venv/bin/activate
    python model/predict.py path/to/image.jpg

Test with a sample CIFAR-10 image:
    python model/predict.py --sample
"""

import argparse
import os
import sys

import cv2
import numpy as np
from tensorflow.keras.models import load_model

# ---------------------------------------------------------------------------
# Configuration (must match training in train_model.py)
# ---------------------------------------------------------------------------
IMG_HEIGHT = 32
IMG_WIDTH = 32
IMG_CHANNELS = 3

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "image_classifier.h5")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.txt")
SAMPLE_IMAGE_PATH = os.path.join(BASE_DIR, "static", "uploads", "test_sample.png")

# Allowed image extensions for validation
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_trained_model(model_path=MODEL_PATH):
    """
    Load the saved Keras model from disk.

    Args:
        model_path: path to image_classifier.h5

    Returns:
        Loaded Keras model
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model file not found: {model_path}\n"
            "Please run: python model/train_model.py"
        )

    print(f"Loading model from: {model_path}")
    model = load_model(model_path)
    print("Model loaded successfully.")
    return model


def load_labels(labels_path=LABELS_PATH):
    """
    Load class label names from labels.txt.

    Each line in labels.txt is one class name.
    Line index matches model output index (0, 1, 2, ...).

    Args:
        labels_path: path to labels.txt

    Returns:
        List of class name strings
    """
    if not os.path.exists(labels_path):
        raise FileNotFoundError(
            f"Labels file not found: {labels_path}\n"
            "Please run: python model/train_model.py"
        )

    with open(labels_path, "r") as label_file:
        labels = [line.strip() for line in label_file if line.strip()]

    print(f"Loaded {len(labels)} labels: {labels}")
    return labels


def read_image_opencv(image_path, verbose=True):
    """
    Read an image file using OpenCV.

    OpenCV loads images in BGR format by default.

    Args:
        image_path: path to image file

    Returns:
        NumPy array (BGR image) or None if read fails
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    if verbose:
        print(f"Image loaded: {image_path} (shape: {image.shape})")
    return image


def preprocess_image(image, verbose=True):
    """
    Preprocess image for model prediction.

    Steps (must match training preprocessing):
        1. Convert BGR (OpenCV) to RGB
        2. Resize to 32x32
        3. Normalize pixel values to [0, 1]
        4. Add batch dimension -> shape (1, 32, 32, 3)

    Args:
        image: OpenCV BGR image array

    Returns:
        Preprocessed NumPy array ready for model.predict()
    """
    # Step 1: BGR to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Step 2: Center-crop to square (improves portrait / human photo recognition)
    height, width = rgb_image.shape[:2]
    crop_size = min(height, width)
    start_y = (height - crop_size) // 2
    start_x = (width - crop_size) // 2
    cropped = rgb_image[start_y:start_y + crop_size, start_x:start_x + crop_size]

    # Step 3: Resize to model input size
    resized = cv2.resize(cropped, (IMG_WIDTH, IMG_HEIGHT))

    # Step 4: Normalize to [0, 1]
    normalized = resized.astype("float32") / 255.0

    # Step 5: Add batch dimension
    batch = np.expand_dims(normalized, axis=0)

    if verbose:
        print(f"Preprocessed shape: {batch.shape}")
    return batch


def predict_image_class(model, image_batch, labels):
    """
    Run prediction and return class name and confidence.

    Args:
        model: loaded Keras model
        image_batch: preprocessed image (1, 32, 32, 3)
        labels: list of class names from labels.txt

    Returns:
        dict with keys:
            - predicted_class (str)
            - confidence (float, 0-100 percentage)
            - class_index (int)
            - all_predictions (list of dicts with class + confidence)
    """
    # Get probability scores for each class
    predictions = model.predict(image_batch, verbose=0)
    probabilities = predictions[0]

    # Index of highest probability
    class_index = int(np.argmax(probabilities))
    confidence_score = float(probabilities[class_index])
    confidence_percent = round(confidence_score * 100, 2)

    predicted_class = labels[class_index]

    # Build full prediction list (useful for debugging / future UI)
    all_predictions = []
    for idx, prob in enumerate(probabilities):
        all_predictions.append(
            {
                "class": labels[idx],
                "confidence": round(float(prob) * 100, 2),
            }
        )

    # Sort by confidence (highest first)
    all_predictions.sort(key=lambda x: x["confidence"], reverse=True)

    result = {
        "predicted_class": predicted_class,
        "confidence": confidence_percent,
        "class_index": class_index,
        "all_predictions": all_predictions,
    }

    return result


def display_prediction(result):
    """
    Print prediction result to the terminal.

    Args:
        result: dictionary returned by predict_image_class()
    """
    print("\n" + "=" * 50)
    print("PREDICTION RESULT")
    print("=" * 50)
    print(f"Predicted Class:  {result['predicted_class']}")
    print(f"Confidence:       {result['confidence']}%")
    print("=" * 50)

    print("\nTop 3 predictions:")
    for i, pred in enumerate(result["all_predictions"][:3], start=1):
        print(f"  {i}. {pred['class']}: {pred['confidence']}%")


def is_valid_image_file(file_path):
    """
    Check if file has a supported image extension.

    Args:
        file_path: path to file

    Returns:
        True if extension is allowed, else False
    """
    extension = os.path.splitext(file_path)[1].lower()
    return extension in ALLOWED_EXTENSIONS


def create_sample_test_image(save_path=SAMPLE_IMAGE_PATH):
    """
    Create a sample test image from CIFAR-10 for quick testing.

    Saves one CIFAR-10 image as PNG in static/uploads/.

    Returns:
        Path to saved sample image
    """
    from tensorflow.keras.datasets import cifar10

    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    (x_train, y_train), _ = cifar10.load_data()
    sample = x_train[0]  # uint8 RGB image

    # OpenCV uses BGR for saving with cv2.imwrite
    bgr_sample = cv2.cvtColor(sample, cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, bgr_sample)

    label_names = load_labels()
    true_label = label_names[int(y_train[0][0])]
    print(f"Sample image saved: {save_path}")
    print(f"True CIFAR-10 label: {true_label}")

    return save_path


def run_prediction(image_path, model=None, labels=None, verbose=False):
    """
    Full prediction pipeline (used by Flask in Module 6).

    Args:
        image_path: path to image file
        model: optional pre-loaded model (loads if None)
        labels: optional pre-loaded labels (loads if None)

    Returns:
        Prediction result dictionary
    """
    if not is_valid_image_file(image_path):
        raise ValueError(
            f"Invalid image file: {image_path}\n"
            f"Allowed types: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        )

    if model is None:
        model = load_trained_model()

    if labels is None:
        labels = load_labels()

    image = read_image_opencv(image_path, verbose=verbose)
    image_batch = preprocess_image(image, verbose=verbose)
    result = predict_image_class(model, image_batch, labels)

    return result


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Predict image class using trained CNN model"
    )
    parser.add_argument(
        "image_path",
        nargs="?",
        default=None,
        help="Path to image file (jpg, png, etc.)",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        help="Use a sample CIFAR-10 image for testing",
    )
    return parser.parse_args()


def main():
    """Main entry point for standalone prediction script."""

    print("=" * 60)
    print("IMAGE RECOGNITION SYSTEM - MODULE 5: PREDICTION")
    print("=" * 60)

    args = parse_arguments()

    # Determine which image to predict
    if args.sample:
        image_path = create_sample_test_image()
    elif args.image_path:
        image_path = args.image_path
    else:
        print("No image provided. Creating sample image for testing...")
        image_path = create_sample_test_image()

    try:
        result = run_prediction(image_path)
        display_prediction(result)
    except (FileNotFoundError, ValueError) as error:
        print(f"Error: {error}")
        sys.exit(1)

    print("\nPrediction completed successfully.")


if __name__ == "__main__":
    main()
