# 🚆 TRACKSCAN: AI-Powered Railway Crack & Defect Detection

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF.svg?logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![Flask](https://img.shields.io/badge/Backend-Flask-black.svg?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Roboflow%20(CC%20BY%204.0)-orange.svg)](https://universe.roboflow.com/23f3001829s-workspace/railway-crack-detection-ezd8g-hojvc)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **An end-to-end computer vision platform powered by custom-trained YOLOv8 and Flask to autonomously detect, localize, and assess railway track cracks and wheel-rail gaps with sub-second latency.**

Railway infrastructure demands continuous, rigorous surveillance to ensure passenger safety and uninterrupted freight logistics. Undetected micro-fractures, rail head fissures, and mechanical track gaps are among the leading causes of hazardous train derailments. Traditional foot-patrol inspections are labor-intensive, hazardous, and prone to human oversight. **TRACKSCAN** addresses these operational bottlenecks by providing automated, high-precision visual defect detection through an intuitive web application, a flexible command-line interface, and an extensible model training and dataset diagnostic pipeline.

---

## 📸 Defect Detection Showcase

![Validation Defect Detections](results/val_batch0_pred.jpg)
*Figure 1: Automated localization and bounding-box identification of structural rail gaps and fractures.*

---

## ⚡ Core Features

- 🎯 **High-Precision Defect Localization**: Custom YOLOv8 neural network fine-tuned on specialized railway imagery to detect rail gaps and crack anomalies.
- 🌐 **Interactive Web Application (TRACKSCAN UI)**: Modern, responsive glassmorphic dark interface with drag-and-drop image uploads, live scanlines, real-time threshold adjustments, and detailed defect logs.
- ⚙️ **Tunable Inference Engine**: Adjust confidence cutoff ($conf$), intersection-over-union ($IoU$), inference resolution ($imgsz$), and maximum detection thresholds directly via the UI or CLI.
- 🖥️ **Dual Inference Modes**:
  - **Web Dashboard**: Browser-based scanning with coordinate visualizers and status badges.
  - **CLI Pipeline**: Headless batch or single-image processing designed for automated edge cameras and inspection drones.
- 📊 **Dataset Health & Diagnostics Suite**: Built-in verification tools (`dataset_analyzer.py` and `check_dataset.py`) for label format validation, bounding box distribution analysis, and duplicate image detection (exact SHA-256 and perceptual hash).
- 🏋️ **Custom Training Workflow**: Ready-to-run training harness (`trainer.py`) supporting hyperparameter tuning, multi-scale augmentations, and evaluation reporting.

---

## 🛠️ Tech Stack

| Domain | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **Primary Language** | **Python 3.10+** | Core logic, deep learning pipelines, and backend services |
| **Object Detection** | **YOLOv8 (Ultralytics)** | State-of-the-art single-stage convolutional detector |
| **Deep Learning Framework** | **PyTorch** | Tensor computations, model checkpointing, GPU acceleration |
| **Computer Vision** | **OpenCV (`opencv-python`)** | Image decoding, annotation rendering, bounding box drawing |
| **Web Backend** | **Flask & Werkzeug** | Lightweight REST API and static asset delivery |
| **Web Frontend** | **HTML5, CSS3, Vanilla JavaScript** | High-contrast industrial design with zero frontend framework overhead |
| **Data Engineering** | **NumPy, Pillow, PyYAML** | Image preprocessing, matrix operations, configuration parsing |
| **Dataset & Annotations**| **Roboflow Universe** | Annotation storage and train/val/test splits (YOLO format) |

---

## 📈 Model Performance & Evaluation

The included model (`pretrained weights/best.pt`) was trained over **150 epochs** on 935 annotated track images. Key validation performance metrics:

| Metric | Result | Description |
| :--- | :--- | :--- |
| **Precision** | **~80.5%** | High accuracy in positive defect classifications |
| **Recall** | **~60.0%** | Defect detection coverage across complex lighting & background clutter |
| **mAP@0.50** | **~62.6%** | Mean Average Precision at IoU threshold 0.50 |
| **mAP@0.50:0.95** | **~28.1%** | Strict multi-threshold localization metric |
| **Inference Speed** | **< 45 ms** | Sub-second real-time detection on standard GPUs |

### Training History & Confusion Matrix

| Training Metrics Across 150 Epochs | Normalized Confusion Matrix |
| :---: | :---: |
| ![Training Curves](results/results.png) | ![Confusion Matrix](results/confusion_matrix_normalized.png) |

---

## 📋 Prerequisites & System Requirements

Ensure your development environment meets the following specifications before installing:

- **Operating System**: Windows 10/11, Ubuntu 20.04+, or macOS (Apple Silicon / Intel).
- **Python**: Version **3.10 or higher** (Python 3.10 - 3.12 recommended).
- **Package Manager**: `pip` (Python package installer).
- **Version Control**: `git`.
- **Hardware Recommendations**:
  - **CPU**: Modern quad-core x86_64 or ARM64 processor (8 GB RAM minimum).
  - **GPU (Optional)**: NVIDIA GPU with CUDA 11.8+ or 12.1+ for accelerated training and real-time video inference.

---

## 🚀 Installation & Local Setup

Follow these step-by-step instructions to get the application running on your local machine:

### 1. Clone the Repository

```bash
git clone https://github.com/kartik6388k-tech/Railway-Crack-Detection.git
cd Railway-Crack-Detection
```

### 2. Set Up a Virtual Environment

It is strongly recommended to isolate dependencies inside a Python virtual environment:

```bash
# On Windows (PowerShell / Command Prompt)
python -m venv venv
venv\Scripts\activate

# On Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Required Dependencies

Install the project dependencies defined in `requirements.txt`:

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Duplicate the provided `.env.example` file to create your active `.env` configuration:

```bash
# On Windows (PowerShell)
Copy-Item .env.example .env

# On Windows (CMD)
copy .env.example .env

# On Linux / macOS
cp .env.example .env
```

The default values in `.env` are pre-tuned for local execution out of the box:
```ini
HOST=127.0.0.1
PORT=5000
FLASK_DEBUG=True
WEIGHTS_PATH="pretrained weights/best.pt"
DEFAULT_CONFIDENCE=0.10
DEFAULT_IOU=0.45
DEFAULT_IMAGE_SIZE=960
DEFAULT_MAX_DETECTIONS=100
KMP_DUPLICATE_LIB_OK=TRUE
```

> **Note for Windows Users**: PyTorch and OpenCV both link Intel OpenMP runtime (`libiomp5md.dll`). The repository automatically sets `os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"` in `detect.py` to prevent multi-runtime abort errors.

---

## 💡 Usage Guide

### 1. Launching the Web Application (TRACKSCAN UI)

Start the Flask application server:

```bash
python app.py
```

Once initialized, open your web browser and navigate to:
```
http://127.0.0.1:5000
```

#### How to Scan via Web Interface:
1. **Upload an Image**: Drag and drop a track photograph onto the dropzone or click to browse (`.jpg`, `.png`, `.webp`).
2. **Configure Parameters (Optional)**: Click the **gear icon** in the top-right corner to reveal the scan settings:
   - **Confidence**: Filter threshold (default: `0.10`).
   - **IoU**: Non-Maximum Suppression overlap threshold (default: `0.45`).
   - **Image Size**: Rescaling resolution for inference (default: `960`).
   - **Device**: Select between `Auto`, `CPU`, or `GPU (0)`.
3. **Run Scan**: Click **Scan for defects**.
4. **Inspect Results**: The interface displays bounding boxes, defect labels, detection confidence percentages, and pixel coordinates. Click **New scan** to reset.

---

### 2. Command-Line Detection (`detect.py`)

Run inference directly from your terminal on any image:

```bash
# Basic scan with default pretrained weights
python detect.py --input "dataset/test/images/Image-072_jpg.rf.97b2a56484d158096aa94981fb275b5c.jpg"

# Custom confidence threshold, display window, and explicit output destination
python detect.py --input "path/to/rail_image.jpg" \
                 --weights "pretrained weights/best.pt" \
                 --conf 0.25 \
                 --iou 0.45 \
                 --imgsz 960 \
                 --output "results/my_scan_result.jpg" \
                 --show
```

#### CLI Arguments Reference:

| Flag | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--input` | `str` | *Required* | Path to input image file |
| `--weights` | `str` | `pretrained weights/best.pt` | Path to trained `.pt` model weights |
| `--output` | `str` | `results/<name>_detected.<ext>` | Destination path for annotated result image |
| `--conf` | `float`| `0.10` | Confidence threshold (0.0 to 1.0) |
| `--iou` | `float`| `0.45` | IoU threshold for Non-Maximum Suppression |
| `--imgsz` | `int` | `960` | Input image dimension for model inference |
| `--max-det` | `int` | `100` | Maximum allowable detections per image |
| `--device` | `str` | `None` (auto) | Compute device: `'cpu'`, `'0'`, etc. |
| `--show` | `flag` | `False` | Display interactive OpenCV result window |

---

### 3. Training a Custom Model (`trainer.py`)

To re-train or fine-tune YOLOv8 on your own track dataset:

```bash
python trainer.py --data-yaml "dataset/data.yaml" \
                  --model yolov8s.pt \
                  --epochs 100 \
                  --batch-size 4 \
                  --image-size 640 \
                  --patience 20
```

Key training parameters:
- `--epochs`: Number of full training epochs (default: `100`).
- `--batch-size`: Batch size (default: `4` for consumer GPUs/CPUs).
- `--image-size`: Square input dimension (default: `640`).
- `--mosaic`, `--scale`, `--fliplr`: Built-in data augmentation multipliers.

---

### 4. Dataset Validation & Analysis Tools

Before running training, validate dataset integrity and inspect bounding box distributions:

```bash
# 1. Structural and label format sanity check
python dataset_analyzer.py --check

# 2. Comprehensive image dimension and aspect ratio analysis
python dataset_analyzer.py --analyze

# 3. Detect duplicate images using SHA-256 or perceptual hash
python dataset_analyzer.py --check-duplicates exact

# 4. Quick split & bounding-box coordinate check
python check_dataset.py
```

---

### 5. REST API Documentation

The Flask backend exposes structured JSON endpoints for programmatic integration:

#### `POST /api/predict`
Executes detection on an uploaded multipart form image.

- **Headers**: `Content-Type: multipart/form-data`
- **Body Form-Data**:
  - `file`: Image file (required, max 50 MB)
  - `conf`: Confidence threshold (optional float, e.g. `0.15`)
  - `iou`: IoU threshold (optional float, e.g. `0.45`)
  - `imgsz`: Input image size (optional int, e.g. `960`)
  - `device`: Compute device (optional string, e.g. `'cpu'`)

**Sample `curl` request**:
```bash
curl -X POST http://127.0.0.1:5000/api/predict \
     -F "file=@path/to/rail_sample.jpg" \
     -F "conf=0.15"
```

**Sample Response**:
```json
{
  "success": true,
  "image_filename": "rail_sample_20261015_231500.jpg",
  "result_image": "rail_sample_detected.jpg",
  "result_image_url": "/results/rail_sample_detected.jpg",
  "total_detections": 1,
  "detections": [
    {
      "class_id": 0,
      "class_name": "railway-gap",
      "confidence": 0.6284,
      "bbox": {
        "x1": 420,
        "y1": 312,
        "x2": 580,
        "y2": 490
      }
    }
  ],
  "parameters": {
    "confidence": 0.15,
    "iou": 0.45,
    "imgsz": 960,
    "max_det": 100
  },
  "timestamp": "2026-10-15T23:15:02.123456"
}
```

#### `GET /api/config`
Retrieves model metadata, class labels, and default parameter constraints.

#### `GET /health`
Returns system status and model readiness.

---

## 📂 Repository Structure

```text
rail-wheel-crack-detection/
├── dataset/                     # YOLO-formatted dataset
│   ├── train/                   # Training split (images + txt labels)
│   ├── valid/                   # Validation split (images + txt labels)
│   ├── test/                    # Test evaluation split (images + txt labels)
│   ├── data.yaml                # Roboflow dataset config & class definitions
│   └── README.dataset.txt       # Dataset overview
├── pretrained weights/
│   └── best.pt                  # Pretrained fine-tuned YOLOv8 weights
├── results/                     # Training evaluation curves & performance plots
│   ├── confusion_matrix_normalized.png
│   ├── results.png              # Loss and mAP curves across 150 epochs
│   ├── results.csv              # Raw metrics logging per epoch
│   └── val_batch0_pred.jpg      # Sample model validation inferences
├── static/
│   ├── css/
│   │   └── style.css            # Industrial-themed stylesheet
│   ├── js/
│   │   └── script.js            # UI interaction & asynchronous API caller
│   ├── results/                 # Annotated output images generated by Web UI
│   └── uploads/                 # Temporary storage for uploaded scans
├── templates/
│   └── index.html               # Web UI template (TRACKSCAN dashboard)
├── .env.example                 # Environment configuration template
├── app.py                       # Flask server & REST API
├── check_dataset.py             # Rapid dataset verification utility
├── dataset_analyzer.py          # In-depth dataset health & duplicate analyzer
├── detect.py                    # Standalone CLI detection script
├── requirements.txt             # Project dependencies
└── trainer.py                   # YOLOv8 training and validation script
```

---

## 🤝 Contributing Guidelines

Contributions, bug reports, and suggestions are warmly welcomed! To contribute to this project:

1. **Fork the Repository**: Click the **Fork** button at the top right of this page.
2. **Create a Feature Branch**:
   ```bash
   git checkout -b feature/improved-detection
   ```
3. **Make Your Changes**: Write clean, readable code and document any new functions or parameters.
4. **Test Your Changes**: Verify dataset health or inference execution:
   ```bash
   python detect.py --input dataset/test/images/Image-072_jpg.rf.97b2a56484d158096aa94981fb275b5c.jpg
   ```
5. **Commit Your Changes**: Follow clear, conventional commit messages:
   ```bash
   git commit -m "feat: add real-time video stream support to detect.py"
   ```
6. **Push to Your Branch**:
   ```bash
   git push origin feature/improved-detection
   ```
7. **Open a Pull Request**: Submit your pull request to the `master` branch with a comprehensive explanation of your enhancements or bug fixes.

---

## 📄 License & Attribution

- **Source Code**: This project is open-source and released under the **[MIT License](LICENSE)**.
- **Dataset**: The railway crack and gap dataset is provided courtesy of Roboflow Universe and licensed under **[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)**.
- **Model Architecture**: Powered by [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), distributed under AGPL-3.0 / Enterprise licenses.

---

## 👤 Author

Developed by **[Kartik Kushwaha](https://github.com/kartik6388k-tech)**.  
For questions, collaboration, or feedback, please open an issue in this repository.
