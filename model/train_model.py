"""
Module 4: Build and Train the CNN Model
---------------------------------------
Creates a Convolutional Neural Network (CNN), trains it on CIFAR-10,
plots accuracy/loss graphs, and saves:
    - model/image_classifier.h5
    - model/labels.txt

Run:
    cd Image_Recognition_System
    source venv/bin/activate
    python model/train_model.py
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.datasets import cifar10
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Dropout, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IMG_HEIGHT = 32
IMG_WIDTH = 32
IMG_CHANNELS = 3
NUM_CLASSES = 10

VALIDATION_SPLIT = 0.2
RANDOM_SEED = 42

# Training hyperparameters
EPOCHS = 15
BATCH_SIZE = 64

# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "image_classifier.h5")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.txt")
ACCURACY_PLOT_PATH = os.path.join(MODEL_DIR, "training_accuracy.png")
LOSS_PLOT_PATH = os.path.join(MODEL_DIR, "training_loss.png")

# CIFAR-10 class names (saved to labels.txt)
CLASS_LABELS = [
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


def load_and_prepare_data():
    """
    Load CIFAR-10 and prepare data for training.

    Steps:
        1. Load train and test sets
        2. Normalize pixel values to [0, 1]
        3. Split training data into train / validation
        4. One-hot encode labels

    Returns:
        x_train, x_val, y_train, y_val, x_test, y_test
    """
    print("Loading and preparing CIFAR-10 dataset...")

    (x_train, y_train), (x_test, y_test) = cifar10.load_data()

    # Normalize images: [0, 255] -> [0, 1]
    x_train = x_train.astype("float32") / 255.0
    x_test = x_test.astype("float32") / 255.0

    # Train / validation split (20% of training data for validation)
    num_samples = x_train.shape[0]
    num_val = int(num_samples * VALIDATION_SPLIT)

    np.random.seed(RANDOM_SEED)
    indices = np.random.permutation(num_samples)

    val_indices = indices[:num_val]
    train_indices = indices[num_val:]

    x_val = x_train[val_indices]
    y_val = y_train[val_indices]
    x_train = x_train[train_indices]
    y_train = y_train[train_indices]

    # One-hot encode labels for multi-class classification
    y_train = to_categorical(y_train, NUM_CLASSES)
    y_val = to_categorical(y_val, NUM_CLASSES)
    y_test = to_categorical(y_test, NUM_CLASSES)

    print(f"Training samples:   {x_train.shape[0]}")
    print(f"Validation samples: {x_val.shape[0]}")
    print(f"Test samples:       {x_test.shape[0]}")

    return x_train, x_val, y_train, y_val, x_test, y_test


def build_cnn_model():
    """
    Build a CNN model for image classification.

    Architecture:
        Conv2D -> MaxPooling2D -> Conv2D -> MaxPooling2D -> Conv2D -> MaxPooling2D
        -> Flatten -> Dense -> Dropout -> Dense (output)

    Returns:
        Compiled Keras Sequential model
    """
    print("Building CNN model...")

    model = Sequential(
        [
            # Block 1: learn basic features (edges, colors)
            Conv2D(32, (3, 3), activation="relu", padding="same", input_shape=(IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),

            # Block 2: learn more complex patterns
            Conv2D(64, (3, 3), activation="relu", padding="same"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),

            # Block 3: learn higher-level features
            Conv2D(128, (3, 3), activation="relu", padding="same"),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),

            # Convert 2D feature maps to 1D vector
            Flatten(),

            # Fully connected layers for classification
            Dense(128, activation="relu"),
            Dropout(0.5),
            Dense(NUM_CLASSES, activation="softmax"),
        ]
    )

    # Compile model with optimizer, loss function, and metric
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )

    print(model.summary())
    return model


def train_model(model, x_train, y_train, x_val, y_val):
    """
    Train the CNN model with validation data.

    Args:
        model: compiled Keras model
        x_train, y_train: training data
        x_val, y_val: validation data

    Returns:
        history object (contains loss and accuracy per epoch)
    """
    print(f"Training model for {EPOCHS} epochs (batch size {BATCH_SIZE})...")
    print("This may take several minutes on CPU. Please wait...")

    history = model.fit(
        x_train,
        y_train,
        batch_size=BATCH_SIZE,
        epochs=EPOCHS,
        validation_data=(x_val, y_val),
        verbose=1,
    )

    return history


def plot_training_graphs(history):
    """
    Plot and save training vs validation accuracy and loss graphs.

    Args:
        history: result from model.fit()
    """
    print("Generating training graphs...")

    epochs_range = range(1, len(history.history["accuracy"]) + 1)

    # Accuracy graph
    plt.figure(figsize=(10, 4))

    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, history.history["accuracy"], label="Training Accuracy")
    plt.plot(epochs_range, history.history["val_accuracy"], label="Validation Accuracy")
    plt.title("Model Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)

    # Loss graph
    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, history.history["loss"], label="Training Loss")
    plt.plot(epochs_range, history.history["val_loss"], label="Validation Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(ACCURACY_PLOT_PATH, dpi=120)
    plt.close()

    # Also save a dedicated loss plot file (as required by project spec)
    plt.figure(figsize=(6, 4))
    plt.plot(epochs_range, history.history["loss"], label="Training Loss")
    plt.plot(epochs_range, history.history["val_loss"], label="Validation Loss")
    plt.title("Model Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_PATH, dpi=120)
    plt.close()

    print(f"Accuracy graph saved to: {ACCURACY_PLOT_PATH}")
    print(f"Loss graph saved to:     {LOSS_PLOT_PATH}")


def evaluate_model(model, x_test, y_test):
    """
    Evaluate trained model on the held-out test set.

    Returns:
        test_loss, test_accuracy
    """
    print("Evaluating model on test set...")
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)
    print(f"Test Loss:     {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f} ({test_accuracy * 100:.2f}%)")
    return test_loss, test_accuracy


def save_model_and_labels(model):
    """
    Save trained model weights and class label names.

    Saves:
        - image_classifier.h5
        - labels.txt (one class name per line)
    """
    print("Saving model and labels...")

    model.save(MODEL_PATH)

    with open(LABELS_PATH, "w") as label_file:
        for label in CLASS_LABELS:
            label_file.write(label + "\n")

    print(f"Model saved to:  {MODEL_PATH}")
    print(f"Labels saved to: {LABELS_PATH}")


def main():
    """Full training pipeline."""

    print("=" * 60)
    print("IMAGE RECOGNITION SYSTEM - MODULE 4: TRAIN CNN MODEL")
    print("=" * 60)

    # Step 1: Load and prepare data
    x_train, x_val, y_train, y_val, x_test, y_test = load_and_prepare_data()

    # Step 2: Build CNN
    model = build_cnn_model()

    # Step 3: Train with validation
    history = train_model(model, x_train, y_train, x_val, y_val)

    # Step 4: Plot accuracy and loss
    plot_training_graphs(history)

    # Step 5: Evaluate on test set
    evaluate_model(model, x_test, y_test)

    # Step 6: Save model and labels
    save_model_and_labels(model)

    print("\n" + "=" * 60)
    print("MODEL TRAINING COMPLETE")
    print("=" * 60)
    print(f"Saved files:")
    print(f"  - {MODEL_PATH}")
    print(f"  - {LABELS_PATH}")
    print(f"  - {ACCURACY_PLOT_PATH}")
    print(f"  - {LOSS_PLOT_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
