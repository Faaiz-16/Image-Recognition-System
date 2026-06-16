# Image Recognition System

A full-stack web application that classifies objects in uploaded images using a Convolutional Neural Network (CNN) trained on the CIFAR-10 dataset. Users upload an image through a web interface and receive real-time predictions with confidence scores.

---

## Project Overview

This project demonstrates an end-to-end machine learning pipeline:

1. **Data preparation** — Load and preprocess CIFAR-10 images
2. **Model training** — Build and train a CNN with TensorFlow/Keras
3. **Prediction** — Classify new images with OpenCV + TensorFlow
4. **Web application** — Flask backend with HTML/CSS/JavaScript frontend

**Supported classes:** airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

---

## Features

- Upload images via a clean web UI (JPG, PNG, WEBP, BMP)
- Live image preview before prediction
- Real-time CNN inference with confidence percentage
- Animated confidence bar and top-3 predictions display
- REST API endpoints (`/upload`, `/predict`, `/health`)
- Standalone CLI prediction script
- Training pipeline with accuracy/loss graphs
- Automated integration and system test suites
- Error handling for invalid files, missing inputs, and large uploads

---

## Technologies Used

| Category | Technology |
|----------|------------|
| Frontend | HTML, CSS, JavaScript |
| Backend | Python, Flask |
| Machine Learning | TensorFlow, Keras |
| Image Processing | OpenCV, Pillow |
| Data & Math | NumPy, Pandas |
| Visualization | Matplotlib |
| Package Management | pip, venv |

**No database** — predictions are returned in the HTTP response; uploads are stored temporarily in `static/uploads/`.

---

## Prerequisites

- **Python 3.9 – 3.12** (TensorFlow does not support Python 3.13+ yet)
- **pip** and **venv**
- macOS, Linux, or Windows

> **macOS note:** Port 5000 is often used by AirPlay Receiver. This app defaults to port **5001** and auto-finds the next free port if needed.

---

## Installation Guide

### 1. Clone or download the project

```bash
cd Image_Recognition_System
```

### 2. Check Python version

```bash
python3 --version
```

Expected: `Python 3.9.x` through `3.12.x`

If needed on macOS:

```bash
brew install python@3.12
python3.12 --version
```

### 3. Create and activate virtual environment

```bash
python3.12 -m venv venv

# macOS / Linux
source venv/bin/activate

# Windows (Command Prompt)
venv\Scripts\activate.bat
```

### 4. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Train the model (first-time setup)

If `model/image_classifier.h5` does not exist:

```bash
python model/train_model.py
```

This downloads CIFAR-10, trains the CNN (~5–15 minutes on CPU), and saves:
- `model/image_classifier.h5`
- `model/labels.txt`
- `model/training_accuracy.png`
- `model/training_loss.png`

---

## How to Run

### Start the web application

```bash
source venv/bin/activate   # if not already active
python app.py
```

Open the URL shown in the terminal, for example:

**http://127.0.0.1:5001**

(If port 5001 is busy, the app uses 5002, 5003, etc.)

### Use the web UI

1. Click **Choose Image**
2. Select an image file
3. Preview the image
4. Click **Predict Object**
5. View predicted class, confidence %, and top 3 results

### Run standalone prediction (CLI)

```bash
python model/predict.py --sample
python model/predict.py path/to/your/image.jpg
```

### Other useful commands

```bash
# Prepare and visualize dataset
python dataset/prepare_dataset.py

# Retrain the model
python model/train_model.py

# Verify full integration (server must be running)
python verify_integration.py

# Run automated tests (server must be running)
python tests/run_tests.py --url http://127.0.0.1:5001
```

---

## Project Structure

```
Image_Recognition_System/
│
├── app.py                      # Flask web server (main entry point)
├── requirements.txt            # Python dependencies
├── README.md                   # Project documentation
├── verify_integration.py       # End-to-end integration tests
│
├── model/
│   ├── train_model.py          # CNN training script
│   ├── predict.py              # Image prediction logic
│   ├── image_classifier.h5     # Trained model weights
│   ├── labels.txt              # Class label names
│   ├── training_accuracy.png   # Training accuracy graph
│   └── training_loss.png       # Training loss graph
│
├── dataset/
│   ├── prepare_dataset.py      # Dataset loading & preprocessing
│   ├── sample_images.png       # Sample visualization output
│   ├── class1/                 # Custom dataset folders (optional)
│   ├── class2/
│   └── class3/
│
├── static/
│   ├── css/
│   │   └── style.css           # UI styles
│   ├── js/
│   │   └── script.js           # Frontend logic (preview, API calls)
│   └── uploads/                # Uploaded images (temporary)
│
├── templates/
│   └── index.html              # Main web page
│
├── tests/
│   └── run_tests.py            # Automated system tests (Module 9)
│
└── venv/                       # Virtual environment (created locally)
```

---

## API Endpoints

| Method | Route | Description |
|--------|-------|-------------|
| `GET` | `/` | Web UI |
| `GET` | `/health` | System health check |
| `POST` | `/upload` | Upload image (form field: `image`) |
| `POST` | `/predict` | Predict class (form field: `image` or `filename`) |

**Example predict response:**

```json
{
  "status": "success",
  "predicted_class": "frog",
  "confidence": 98.93,
  "top_predictions": [
    {"class": "frog", "confidence": 98.93},
    {"class": "cat", "confidence": 0.77},
    {"class": "dog", "confidence": 0.19}
  ]
}
```

---

## Screenshots

> Add screenshots of your running application here for your portfolio/resume.

| Screenshot | Description |
|------------|-------------|
| `docs/screenshots/home.png` | Home page with upload UI |
| `docs/screenshots/preview.png` | Image preview after selection |
| `docs/screenshots/result.png` | Prediction result with confidence |
| `docs/screenshots/training_graphs.png` | Training accuracy/loss graphs |

**Placeholder paths** — capture screenshots and save them under `docs/screenshots/`:

1. Run `python app.py` and open the web UI
2. Upload an image and run a prediction
3. Open `model/training_accuracy.png` for training results

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| `No matching distribution found for tensorflow` | Use Python 3.12: `python3.12 -m venv venv` |
| `Operation not permitted` creating venv | Grant Terminal Full Disk Access, or move project out of Desktop |
| Port already in use | `lsof -ti :5001 \| xargs kill -9` or let app auto-pick next port |
| Model file not found | Run `python model/train_model.py` |
| Low accuracy on custom photos | Model trained on CIFAR-10 (32×32); use similar object images |

---

## Future Improvements

- [ ] **Transfer learning** — Use pre-trained models (ResNet, MobileNet) for better accuracy on real photos
- [ ] **Larger input size** — Support 224×224 images for higher-quality predictions
- [ ] **Custom dataset training** — Web UI to upload training images by class
- [ ] **GPU acceleration** — Enable CUDA training for faster model updates
- [ ] **Model versioning** — Track and compare multiple trained models
- [ ] **Batch prediction** — Upload multiple images at once
- [ ] **User history** — Optional SQLite log of past predictions
- [ ] **Docker deployment** — Containerize for cloud hosting
- [ ] **Dark mode** — UI theme toggle
- [ ] **Export results** — Download prediction report as PDF/JSON

---

## Author

Built as an internship-level full-stack ML project demonstrating Python, Flask, TensorFlow, and OpenCV integration.

---

## License

This project is for educational and portfolio use.
