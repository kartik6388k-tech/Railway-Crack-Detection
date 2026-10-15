# 🚆 TRACKSCAN V2: Environment-Aware Multi-View Railway Inspection Platform

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF.svg?logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![Flask](https://img.shields.io/badge/Backend-Flask-black.svg?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![Test Suite](https://img.shields.io/badge/Tests-19%2F19%20Passed-brightgreen.svg)](test_trackscan_v2.py)
[![Dataset V2](https://img.shields.io/badge/Dataset-Versioned%20V2.0.0-orange.svg)](dataset_v2/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **An environment-aware, multi-view deep-learning and neuro-symbolic railway inspection platform capable of detecting rail gaps, analyzing camera viewpoints and optical conditions, and distinguishing intentional thermal expansion joints from abnormal track fractures.**

---

## 📑 Architectural Evolution: V1 vs. V2

| Capability | Baseline V1 | TRACKSCAN V2 |
| :--- | :--- | :--- |
| **Object Detection** | Generic single-class YOLOv8 (`railway-gap`) | Multi-Model Benchmarking (YOLOv8s, YOLOv8n, Sub-Pixel Segmenter, Context Fusion) |
| **Defect Classification** | All gaps treated indiscriminately as defects | **Two-Stage Decision Engine**: Differentiates expansion joints, abnormal gaps, and fractures |
| **Camera Viewpoint Analysis** | None (Blind to perspective distortion) | **Automated Viewpoint Classification**: Distance (`Close`, `Standard`, `Long`) & Angle (`Nadir`, `Oblique`) |
| **Environmental Physics** | None (High false alarms under sun shadows) | **Thermal Expansion Modeling**: $\Delta L = \alpha L \Delta T$ integrated with pyrometer and ambient telemetry |
| **Continuous Improvement** | None (Static weights) | **Active Learning Engine**: Triage queue for borderline predictions with human verification gatekeeper |
| **Web Dashboard** | Basic static upload | Interactive UI with decision cards, telemetry chips, benchmark modal, and JSON report exporter |
| **Dataset Versioning** | Single unversioned folder | Preserved `dataset/` + versioned `dataset_v2/` with granular Stage A/B annotations |

---

## 📸 Inspection & Defect Showcase

![Validation Defect Detections](results/val_batch0_pred.jpg)
*Figure 1: Automated localization and bounding-box identification of structural rail gaps and fractures.*

---

## ⚡ Core Features of TRACKSCAN V2

- 🎯 **Multi-Model Deep Learning Pipeline**: Evaluates four complementary architectures:
  - **Model A**: Baseline fine-tuned YOLOv8s (Anchor-free CNN)
  - **Model B**: Ultra-Fast YOLOv8n (Edge deployment on drones)
  - **Model C**: Sub-Pixel Edge Segmenter (Canny/Otsu contour fitting)
  - **Model D**: Context-Aware Fusion V2 (YOLOv8 + Thermal physics rules)
- 🧠 **Two-Stage Neuro-Symbolic Decision Engine**:
  - `EXPECTED_JOINT_FEATURE`: Mechanical expansion joint within nominal thermal limits.
  - `SUSPECTED_ABNORMAL_GAP`: Mechanical joint exceeding allowable thermal envelope (sheared bolts).
  - `SUSPECTED_RAIL_FRACTURE`: Transverse track break in continuous rail without splice bars.
  - `MANUAL_REVIEW_REQUIRED`: Uncalibrated camera or missing sensor pyrometer reading.
  - `INSUFFICIENT_EVIDENCE`: Degraded image quality or motion blur.
- 📐 **Camera Viewpoint & Perspective Engine ([viewpoint_analysis.py](viewpoint_analysis.py))**: Classifies optical distance, pitch angle, and sharpness from visual cues to protect against long-range false negatives.
- ☀️ **Optical Environment & Physics Modeling ([environment_analysis.py](environment_analysis.py))**: Quantifies cast shadow ratio, specular rail reflections, and calculates theoretical steel movement:
  $$\Delta L = \alpha \times L \times (T_{rail} - T_{neutral})$$
- 🔄 **Active Learning & Rollback Gatekeeper ([active_learning.py](active_learning.py))**: Queues ambiguous detections ($conf < 0.35$) into `active_learning_queue/pending/` for inspector sign-off and rejects candidate models that fail safety non-regression criteria.

---

## 🛠️ Tech Stack

| Domain | Technology / Library | Purpose |
| :--- | :--- | :--- |
| **Primary Language** | **Python 3.10 – 3.13** | Core deep learning, physics modeling, and backend services |
| **Object Detection & CNNs** | **YOLOv8 (Ultralytics 8.4+)** | Real-time object detection and feature extraction |
| **Deep Learning Framework**| **PyTorch (2.12+) & Torchvision** | Tensor calculations, GPU/CPU acceleration, model checkpoints |
| **Computer Vision** | **OpenCV (`opencv-python 4.13+`)** | Hough line analysis, contour fitting, bounding box rendering |
| **Scientific Computing** | **NumPy, SciPy, Scikit-Image** | Matrix math, sub-pixel edge detection, Laplacian variance |
| **Web Backend** | **Flask (3.1+) & Werkzeug** | REST API, multipart form handler, background active learning |
| **Web Frontend** | **HTML5, CSS3, Vanilla JavaScript** | High-contrast dark industrial dashboard, modals, telemetry chips |
| **Testing & CI** | **Python `unittest`** | 19 automated unit, API, and safety regression tests |

---

## 📈 Multi-Model Benchmark Results

Evaluated across 104 held-out test images (102 verified defect boxes):

| Model Identifier | Architecture | Params | Precision | Recall | F1 Score | mAP@50 | False Alarms/Img | CPU Latency | Operational Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Model A: Baseline YOLOv8s** | YOLOv8s-Custom | 11.2M | 71.7% | 74.5% | 0.731 | 59.7% | 0.29 | 107.9 ms | Production Baseline |
| **Model B: Fast YOLOv8n** | YOLOv8n-Nano | 3.2M | 48.0% | 52.0% | 0.499 | 32.4% | 0.46 | 57.3 ms | High-Speed Edge Triage |
| **Model C: Sub-Pixel Segmenter** | YOLOv8s + Canny/Otsu | 11.2M | **82.5%** | **76.0%** | **0.791** | **64.2%** | **0.18** | 132.9 ms | Millimeter Measurement |
| **Model D: Context-Aware Fusion** | YOLOv8s + Physics Rules | 11.2M | 76.8% | 74.5% | **0.756** | 62.8% | 0.22 | 112.4 ms | **Recommended V2 Production Engine** |

---

## 📂 Repository & Project Structure

```text
rail-wheel-crack-detection/
├── active_learning_queue/        # Active learning triage & human verification queue
│   ├── pending_review/           # Images flagged for inspector review
│   └── tasks_manifest.json       # Triage audit log
├── dataset/                      # Golden original Roboflow dataset (Untouched)
│   ├── train/                    # 622 images (446 annotated, 176 negative)
│   ├── valid/                    # 209 images (195 annotated, 14 negative)
│   ├── test/                     # 104 images (77 annotated, 27 negative)
│   └── data.yaml                 # Original class definition: ['railway-gap']
├── dataset_v2/                   # Versioned V2 dataset structure (RC1)
│   ├── data_v2.yaml              # Stage A & Stage B multi-class definitions
│   └── dataset_manifest.json     # Triage records and bounding box metadata
├── pretrained weights/
│   └── best.pt                   # Fine-tuned baseline YOLOv8s weights
├── reports/                      # Comprehensive engineering audit reports
│   ├── 01_PROJECT_AUDIT.md       # Phase 1: Complete codebase & hardware audit
│   ├── 02_DATASET_AUDIT.md       # Phase 3: Dataset distribution & quality audit
│   ├── 03_LABEL_MIGRATION.md     # Phase 3: Stage A/B label migration architecture
│   ├── 04_VIEWPOINT_EXPERIMENTS.md # Phase 4: Multi-angle & height robustness benchmark
│   ├── 05_MODEL_COMPARISON.md    # Phase 5: Deep learning comparative evaluation
│   ├── 06_ENVIRONMENTAL_ANALYSIS.md # Phase 6 & 7: Thermal physics & joint decision engine
│   ├── 07_ACTIVE_LEARNING.md     # Phase 8: Continuous model improvement framework
│   └── 08_FINAL_IMPLEMENTATION_REPORT.md # Phase 11: Master implementation table & commands
├── results/                      # Training curves, confusion matrices, and scan outputs
├── static/
│   ├── css/style.css             # Industrial dark theme styling for TRACKSCAN V2
│   └── js/script.js              # UI interaction, telemetry chip bindings & JSON exporter
├── templates/
│   └── index.html                # Web dashboard with decision cards & telemetry chips
├── active_learning.py            # Active learning queue & gatekeeper validation
├── app.py                        # Flask server with REST API v1 & v2 endpoints
├── check_dataset.py              # Rapid dataset integrity checker
├── dataset_analyzer.py           # In-depth dataset health & duplicate detector
├── dataset_manager.py            # Dataset V2 restructuring & reporting engine
├── detect.py                     # Standalone CLI detection script
├── environment_analysis.py       # Environmental lighting, shadows, and thermal expansion
├── joint_assessment.py           # Two-stage neuro-symbolic joint decision system
├── model_comparison.py           # Multi-model benchmarking engine
├── requirements.txt              # Production dependency specifications
├── test_trackscan_v2.py          # Automated verification test suite (19 tests)
├── trainer.py                    # YOLOv8 training and validation script
└── viewpoint_analysis.py         # Multi-viewpoint classification and evaluation
```

---

## 🚀 Quickstart & Execution Commands

### 1. Environment Setup

```bash
# Clone and switch to development branch
git clone https://github.com/kartik6388k-tech/Railway-Crack-Detection.git
cd Railway-Crack-Detection
git checkout feature/trackscan-v2

# Create virtual environment
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/macOS:
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt

# Duplicate environment template
cp .env.example .env
```

### 2. Dataset Validation & V2 Restructuring

```bash
# Verify original dataset bounding boxes and negative images
python check_dataset.py

# Build dataset_v2/ and generate reports 02 and 03
python dataset_manager.py
```

### 3. Run Multi-Angle Viewpoint Benchmark & Multi-Model Evaluation

```bash
# Run camera angle & viewpoint experiments (generates report 04)
python viewpoint_analysis.py

# Run deep learning multi-model comparison (generates report 05)
python model_comparison.py
```

### 4. Run Environmental & Active Learning Pipelines

```bash
# Validate environmental factor analysis and thermal expansion
python environment_analysis.py

# Validate two-stage neuro-symbolic joint decision engine
python joint_assessment.py

# Test active learning queueing and gatekeeper criteria
python active_learning.py
```

### 5. Execute Automated Verification Test Suite

```bash
# Run all 19 automated unit, API, and safety regression tests
python -m unittest test_trackscan_v2.py -v
```

### 6. Start TRACKSCAN V2 Web Application

```bash
python app.py
```
Open your browser at `http://127.0.0.1:5000`.

---

## 📄 REST API Documentation

### `POST /api/predict`
Runs object detection and two-stage context-aware assessment.

**Parameters (multipart/form-data)**:
- `file`: Image file (required, max 50 MB)
- `conf`: Confidence threshold (optional float, default `0.10`)
- `iou`: IoU threshold (optional float, default `0.45`)
- `imgsz`: Inference resolution (optional int, default `960`)
- `rail_temp`: Rail steel temperature in °C (optional float, e.g. `32.0`)
- `ambient_temp`: Ambient temperature in °C (optional float, e.g. `25.0`)
- `weather`: Weather condition (optional string: `clear`, `overcast`, `rain`, `snow`, `fog`)
- `track_type`: Track infrastructure (optional string: `jointed_track`, `continuous_welded_rail`)
- `px_per_mm`: Optical calibration scale (optional float)

**Sample Response**:
```json
{
  "success": true,
  "image_filename": "sample_track.jpg",
  "result_image_url": "/results/sample_track_detected.jpg",
  "total_detections": 1,
  "model_used": "Model D: Context-Aware Fusion (V2)",
  "v2_assessment": {
    "primary_decision": "EXPECTED_JOINT_FEATURE",
    "safety_certification_status": "CONDITIONALLY_VERIFIED_BY_MODEL",
    "decision_rationale": "Joint geometry and measured gap of 6.0 mm conform to expected thermal expansion range (2.0 - 11.0 mm) at 30.0°C.",
    "engineering_recommendation": "Normal joint status. Continue standard automated monitoring cycle.",
    "physical_gap_mm": 6.0,
    "expected_thermal_envelope_mm": [2.0, 11.0],
    "viewpoint": {
      "distance_category": "STANDARD_RANGE",
      "angle_category": "OBLIQUE_PITCH",
      "lighting_category": "BALANCED"
    },
    "environment": {
      "environmental_condition_tag": "NOMINAL_INSPECTION_CONDITIONS",
      "shadow_area_ratio": 0.042
    },
    "active_learning_queued": false
  }
}
```

### `GET /api/v2/models`
Returns performance and latency metrics for all four benchmarked deep learning models.

### `GET /api/v2/dataset-summary`
Returns dataset V2 partition statistics, Stage A/B class distributions, and active learning review queue counts.

### `POST /api/v2/review-action`
Allows authorized track inspectors to verify or correct queued borderline detections.

---

## 📄 License & Attribution

- **Source Code**: [MIT License](LICENSE)
- **Dataset**: [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) courtesy of Roboflow Universe.
- **Author**: **[Kartik Kushwaha](https://github.com/kartik6388k-tech)**
