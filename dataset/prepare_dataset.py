"""
Module 3: Dataset Preparation
-------------------------------
This script loads, preprocesses, and visualizes image data for training.

Recommended dataset: CIFAR-10 (built into TensorFlow/Keras).
You can also load images from local folders (dataset/class1, class2, ...).

Run:
    cd Image_Recognition_System
    source venv/bin/activate
    python dataset/prepare_dataset.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.utils import to_categorical

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
# Image size used by the model (CIFAR-10 is already 32x32)
IMG_HEIGHT = 32
IMG_WIDTH = 32
IMG_CHANNELS = 3

# Fraction of training data used for validation during training
VALIDATION_SPLIT = 0.2

# Random seed for reproducible splits
RANDOM_SEED = 42

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")
CUSTOM_DATA_DIR = DATASET_DIR  # folders: class1/, class2/, class3/, ...
SAMPLE_OUTPUT_PATH = os.path.join(DATASET_DIR, "sample_images.png")


# ---------------------------------------------------------------------------
# CIFAR-10 class names (10 categories)
# ---------------------------------------------------------------------------
CIFAR10_LABELS = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def load_cifar10_dataset():
    """
    Load the CIFAR-10 dataset from TensorFlow/Keras.

    CIFAR-10 contains 60,000 color images (32x32) in 10 classes.
    Keras automatically splits:
        - 50,000 training images
        - 10,000 test images

    Returns:
        x_train, y_train, x_test, y_test (NumPy arrays)
    """
    print("Loading CIFAR-10 dataset...")
    (x_train, y_train), (x_test, y_test) = cifar10.load_data()

    print(f"Training images shape: {x_train.shape}")
    print(f"Training labels shape: {y_train.shape}")
    print(f"Test images shape:     {x_test.shape}")
    print(f"Test labels shape:     {y_test.shape}")

    return x_train, y_train, x_test, y_test


def load_custom_dataset(data_dir=CUSTOM_DATA_DIR):
    """
    Load images from folder structure (one subfolder per class).

    Expected structure:
        dataset/
            class1/
                img1.jpg
                img2.jpg
            class2/
                ...
            class3/
                ...

    Returns:
        x_data, y_data, class_names (NumPy arrays + list of label names)
    """
    print(f"Loading custom dataset from: {data_dir}")

    # ImageDataGenerator loads images from directories
    datagen = ImageDataGenerator(rescale=1.0 / 255.0)

    generator = datagen.flow_from_directory(
        data_dir,
        target_size=(IMG_HEIGHT, IMG_WIDTH),
        batch_size=1,
        class_mode="categorical",
        shuffle=False,
    )

    # Collect all images and labels from the generator
    images = []
    labels = []

    for i in range(generator.samples):
        batch_x, batch_y = generator[i]
        images.append(batch_x[0])
        labels.append(batch_y[0])

    x_data = np.array(images, dtype=np.float32)
    y_data = np.array(labels, dtype=np.float32)
    class_names = list(generator.class_indices.keys())

    print(f"Custom images shape: {x_data.shape}")
    print(f"Custom labels shape: {y_data.shape}")
    print(f"Classes found: {class_names}")

    return x_data, y_data, class_names


def preprocess_images(x_train, x_test):
    """
    Preprocess image pixel values.

    Steps:
        1. Ensure values are float32
        2. Normalize pixel values from [0, 255] to [0, 1]

    Note: CIFAR-10 from Keras uses uint8 [0, 255].
    Custom loader above already rescales to [0, 1].

    Returns:
        Normalized x_train, x_test
    """
    print("Preprocessing images...")

    # Convert to float for safe division
    x_train = x_train.astype("float32")
    x_test = x_test.astype("float32")

    # Normalize only if pixels are still in 0-255 range
    if x_train.max() > 1.0:
        x_train /= 255.0
    if x_test.max() > 1.0:
        x_test /= 255.0

    print(f"Train pixel range after normalize: {x_train.min():.2f} to {x_train.max():.2f}")
    print(f"Test pixel range after normalize:  {x_test.min():.2f} to {x_test.max():.2f}")

    return x_train, x_test


def create_train_validation_split(x_train, y_train, validation_split=VALIDATION_SPLIT):
    """
    Split training data into training and validation sets.

    Why validation split?
        - Training set: used to update model weights
        - Validation set: used to check performance during training
        - Test set: held out until final evaluation (from CIFAR-10)

    Args:
        x_train: training images
        y_train: training labels
        validation_split: fraction reserved for validation (e.g. 0.2 = 20%)

    Returns:
        x_train, x_val, y_train, y_val
    """
    print(f"Creating train/validation split ({int(validation_split * 100)}% validation)...")

    num_samples = x_train.shape[0]
    num_val = int(num_samples * validation_split)

    # Shuffle indices for random split
    np.random.seed(RANDOM_SEED)
    indices = np.random.permutation(num_samples)

    val_indices = indices[:num_val]
    train_indices = indices[num_val:]

    x_val = x_train[val_indices]
    y_val = y_train[val_indices]
    x_train_split = x_train[train_indices]
    y_train_split = y_train[train_indices]

    print(f"Training samples:   {x_train_split.shape[0]}")
    print(f"Validation samples: {x_val.shape[0]}")

    return x_train_split, x_val, y_train_split, y_val


def encode_labels(y_train, y_val, y_test, num_classes=10):
    """
    Convert integer labels to one-hot encoded vectors.

    Example: label 3 (cat) -> [0, 0, 0, 1, 0, 0, 0, 0, 0, 0]

    Returns:
        y_train, y_val, y_test (one-hot encoded)
    """
    print("Encoding labels to one-hot format...")

    y_train_encoded = to_categorical(y_train, num_classes=num_classes)
    y_val_encoded = to_categorical(y_val, num_classes=num_classes)
    y_test_encoded = to_categorical(y_test, num_classes=num_classes)

    return y_train_encoded, y_val_encoded, y_test_encoded


def display_sample_images(images, labels, class_names, num_samples=9, save_path=SAMPLE_OUTPUT_PATH):
    """
    Display and save a grid of sample images with their class names.

    Args:
        images: image array (normalized 0-1 or uint8 0-255)
        labels: integer labels or one-hot labels
        class_names: list of class name strings
        num_samples: number of images to show
        save_path: where to save the plot image
    """
    print(f"Displaying {num_samples} sample images...")

    plt.figure(figsize=(10, 10))

    for i in range(num_samples):
        plt.subplot(3, 3, i + 1)

        # Prepare image for display (matplotlib expects 0-1 or 0-255)
        img = images[i]
        if img.max() <= 1.0:
            display_img = img
        else:
            display_img = img / 255.0

        plt.imshow(display_img)
        plt.axis("off")

        # Get label index (handle one-hot or integer labels)
        if len(labels[i].shape) == 0 or labels[i].ndim == 1 and labels[i].shape[0] == 1:
            label_idx = int(labels[i])
        else:
            label_idx = int(np.argmax(labels[i]))

        plt.title(class_names[label_idx], fontsize=10)

    plt.suptitle("Sample Images from Dataset", fontsize=14)
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()

    print(f"Sample image grid saved to: {save_path}")


def main():
    """Main pipeline: load -> preprocess -> split -> encode -> visualize."""

    print("=" * 60)
    print("IMAGE RECOGNITION SYSTEM - MODULE 3: DATASET PREPARATION")
    print("=" * 60)

    # ------------------------------------------------------------------
    # Step 1: Load CIFAR-10 dataset (recommended for beginners)
    # ------------------------------------------------------------------
    x_train, y_train, x_test, y_test = load_cifar10_dataset()
    class_names = CIFAR10_LABELS
    num_classes = len(class_names)

    # ------------------------------------------------------------------
    # Optional: Load custom folder dataset instead
    # Uncomment below if you have images in dataset/class1, class2, ...
    # ------------------------------------------------------------------
    # x_custom, y_custom, class_names = load_custom_dataset()
    # num_classes = len(class_names)
    # # For custom data, split train/test manually with NumPy:
    # num_samples = x_custom.shape[0]
    # np.random.seed(RANDOM_SEED)
    # indices = np.random.permutation(num_samples)
    # split = int(num_samples * 0.8)
    # x_train, x_test = x_custom[indices[:split]], x_custom[indices[split:]]
    # y_train, y_test = y_custom[indices[:split]], y_custom[indices[split:]]

    # ------------------------------------------------------------------
    # Step 2: Preprocess images (normalize pixel values)
    # ------------------------------------------------------------------
    x_train, x_test = preprocess_images(x_train, x_test)

    # ------------------------------------------------------------------
    # Step 3: Train / validation split (from training set only)
    # ------------------------------------------------------------------
    x_train, x_val, y_train, y_val = create_train_validation_split(x_train, y_train)

    # ------------------------------------------------------------------
    # Step 4: One-hot encode labels for multi-class classification
    # ------------------------------------------------------------------
    y_train, y_val, y_test = encode_labels(y_train, y_val, y_test, num_classes=num_classes)

    # ------------------------------------------------------------------
    # Step 5: Display sample images
    # ------------------------------------------------------------------
    # Use original uint8 training batch for clearer colors in the plot
    (x_raw, y_raw), _ = cifar10.load_data()
    display_sample_images(x_raw, y_raw, class_names)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("DATASET PREPARATION COMPLETE")
    print("=" * 60)
    print(f"Classes ({num_classes}): {class_names}")
    print(f"Final training shape:   {x_train.shape}, labels: {y_train.shape}")
    print(f"Final validation shape: {x_val.shape}, labels: {y_val.shape}")
    print(f"Final test shape:       {x_test.shape}, labels: {y_test.shape}")
    print("=" * 60)


if __name__ == "__main__":
    main()
