# 🚆 TRACKSCAN V2.1: Environment-Aware Multi-View Railway Inspection Platform

[![Python Version](https://img.shields.io/badge/Python-3.10%2B-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-00FFFF.svg?logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask-black.svg?logo=flask&logoColor=white)](https://flask.palletsprojects.com/)
[![OpenCV](https://img.shields.io/badge/Computer%20Vision-OpenCV-5C3EE8.svg?logo=opencv&logoColor=white)](https://opencv.org/)
[![Test Suite](https://img.shields.io/badge/Tests-21%2F21%20Passed-brightgreen.svg)](test_trackscan_v2.py)
[![Dataset](https://img.shields.io/badge/Dataset-CC%20BY%204.0-orange.svg)](dataset/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

> **An industrial-grade railway gap detection and track condition triage platform combining anchor-free YOLOv8 deep learning with physics-based environmental modeling ($\Delta L = \alpha L \Delta T$), viewpoint geometry analysis, two-stage neuro-symbolic joint classification, and human-verified active learning.**

---

## 📌 Executive Overview

Traditional computer vision models treat all visible rail gaps indiscriminately as defects, triggering frequent false alarms at intentional mechanical expansion joints and under harsh sunlight shadows. **TRACKSCAN V2.1** resolves this with a **two-stage hybrid architecture**:

1. **Stage 1 (Deep Vision)**: A domain-trained, environmentally augmented YOLOv8s CNN localizes candidate gaps, cracks, and track anomalies.
2. **Stage 2 (Neuro-Symbolic Reasoning & Physics)**: Visual geometry (splice bar / fishplate presence, transverse orientation, aspect ratio) is fused with real-time pyrometer temperatures ($\Delta L = \alpha \cdot L \cdot \Delta T$) and optical environment metrics (contrast, shadows, specular glints) to deterministically certify joint nominality or escalate track fractures.

### ✨ Key Highlights

- **Champion Model F** achieves **69.50% mAP@50** with **27.3 FPS** on CPU — +8.16% over baseline
- **Two-stage neuro-symbolic reasoning** eliminates false alarms at expansion joints
- **Physics-based thermal modeling** validates gap widths against thermal expansion envelopes
- **Active learning pipeline** with human-in-the-loop verification and safety gatekeeper
- **Production-ready Flask dashboard** with real-time inference, telemetry, and model switching
- **21/21 automated tests** passing across taxonomy, physics, rules, gatekeeper, and REST APIs

---

## 🏗️ System Architecture & Workflow

```mermaid
flowchart TD
    A["Raw Track Image\n(Drone / Rail Cart / Handheld)"] --> B["Viewpoint & Environment Analysis\n(viewpoint_analysis.py / environment_analysis.py)"]
    B --> C["Stage 1: YOLOv8 Detection Engine\n(Model F Champion / Model A Baseline)"]
    C --> D{"Detection Confidence\nvs Threshold"}
    D -- "conf < 0.35 (Ambiguous)" --> E["Active Learning Queue\n(active_learning.py / pending_review)"]
    E --> F["Human Track Inspector Review\n(/api/v2/review-action)"]
    F --> G["Safety Gatekeeper Validation\n(No regression on missed detections)"]
    D -- "conf >= 0.35" --> H["Stage 2: Neuro-Symbolic Decision Engine\n(joint_assessment.py)"]
    I["Environmental Telemetry\n(Rail Temp, Ambient Temp, Track Type)"] --> H
    H --> J{"Engineering Assessment"}
    J --> K["EXPECTED_JOINT_FEATURE\n(Nominal Expansion Joint within Thermal Envelope)"]
    J --> L["SUSPECTED_ABNORMAL_GAP\n(Exceeds Thermal Allowance / Sheared Bolts)"]
    J --> M["SUSPECTED_RAIL_FRACTURE\n(Continuous Rail Break / No Fishplates)"]
    J --> N["MANUAL_REVIEW_REQUIRED\n(Missing Pyrometer / Uncalibrated Camera)"]
    J --> O["INSUFFICIENT_EVIDENCE\n(Motion Blur / Severe Glare / Occlusion)"]
```

---

## 📈 Verified Model Performance Benchmarks

All models were evaluated on the **exact same frozen test dataset** (104 images, 102 verified defect targets) under identical standardized evaluation parameters (`imgsz=640`, IoU=0.45).

| Model Identifier | Architecture / Weights | Initialized From | Epochs | Precision | Recall | F1 Score | mAP@50 | mAP@50-95 | CPU Latency | Operational Status |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Model A: Baseline YOLOv8s** | `pretrained weights/best.pt` | Domain Checkpoint | Baseline | **85.14%** | 58.82% | 0.6958 | 61.34% | 28.32% | 99.5 ms | Production Baseline |
| **Model B: Off-the-Shelf YOLOv8n** | `yolov8n.pt` | COCO Pretrained | 0 | 0.00% | 0.00% | 0.0000 | 0.00% | 0.00% | 44.1 ms | Untrained Baseline (COCO-only) |
| **Model E: Fine-Tuned YOLOv8n** | `runs/v21/v21_yolov8n_finetune/weights/best.pt` | COCO `yolov8n.pt` | 5 | 59.25% | 45.10% | 0.5121 | 43.25% | 17.41% | 44.1 ms | Lightweight Edge Triage (22.7 FPS) |
| **Model F: YOLOv8s Augmented** | `runs/v21/v21_yolov8s_augmented/weights/best.pt` | Baseline Checkpoint | 35 (best: 15) | 82.76% | **60.78%** | **0.7009** | **69.50%** | **31.88%** | **36.6 ms** | 🏆 **Champion Model (ACCEPTED)** |

### 🔍 Key Benchmark Findings
- **Model F achieves best overall performance**: $+8.16\%$ mAP@50 and $+3.33\%$ relative recall gain over Model A baseline, with faster inference ($36.6\text{ ms}$ / $27.3\text{ FPS}$ on CPU).
- **Safety Gatekeeper Accepted**: Model F passed gatekeeper invariant validation by lowering the missed detection rate from $41.18\%$ to $39.22\%$ while improving mAP@50.
- **Model B Confirms Domain Specialization Need**: Standard COCO weights achieve $0.0\%$ detection on railway gaps, proving that domain transfer learning is strictly necessary.
- **Model E Edge Feasibility**: YOLOv8n operates at $>22\text{ FPS}$ on standard CPU, making it suitable for low-power edge compute units.

---

## 🚦 Implementation Status Matrix

| Subsystem / Feature | Module | Status | Verification Evidence |
| :--- | :--- | :---: | :--- |
| **YOLOv8 Object Detection** | `detect.py`, `app.py` | ✅ **Complete** | CLI inference and Flask integration tested with Model A & Model F checkpoints |
| **Two-Stage Decision Engine** | `joint_assessment.py` | ✅ **Complete** | 5 engineering states validated across 4 comprehensive unit test scenarios |
| **Thermal Physics Modeling** | `environment_analysis.py` | ✅ **Complete** | $\Delta L = \alpha L \Delta T$ expansion/contraction formulas verified with unit tests |
| **Viewpoint Geometry Engine** | `viewpoint_analysis.py` | ✅ **Complete** | Nadir/oblique pitch, distance range, and Laplacian blur scoring implemented |
| **Active Learning Triage Queue** | `active_learning.py` | ✅ **Complete** | Low-confidence queuing, inspector sign-off, and gatekeeper safety invariants verified |
| **Dynamic Model Switcher** | `app.py` (`/api/v2.1/switch-model`) | ✅ **Complete** | In-memory hot swapping without server restart tested and verified |
| **Full-Stack Web Dashboard** | `app.py`, `templates/`, `static/` | ✅ **Complete** | Modern dark-theme UI with telemetry chips, decision cards, benchmark modal, and JSON exporter |
| **Multi-Model Training Pipeline** | `trainer_v21.py` | ✅ **Complete** | Model E & F training with env augmentations, caching, and gatekeeper validation |
| **Model Benchmarking Engine** | `model_comparison.py` | ✅ **Complete** | Multi-model evaluation on frozen test set with IoU/latency metrics |
| **Automated Test Suite** | `test_trackscan_v2.py` | ✅ **Complete** | 21/21 passing tests covering taxonomy, physics, rules, gatekeeper, and REST APIs |
| **Automated Active Retraining Loop** | `active_learning.py` | ⚠️ **Experimental** | Human review queue is production-ready; automated background retraining trigger is staged |
| **Sub-Pixel Metric Calibration** | `joint_assessment.py` | ⚠️ **Experimental** | Supported via optional `px_per_mm` input or estimated standard rail-head width ($70\text{ mm}$) |

---

## 📊 Dataset Structure & Specifications

The project maintains clean separation between the original golden dataset and versioned structures:

### 1. Golden Original Dataset (`dataset/`)
- **Source**: Roboflow Universe (`railway-crack-detection-ezd8g-hojvc v1`)
- **License**: Creative Commons Attribution 4.0 International ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/))
- **Total Images**: 935 images across 3 splits (preserved 100% untouched):
  - `train/`: 622 images (446 annotated with gaps, 176 verified negative background images)
  - `valid/`: 209 images (195 annotated, 14 negative images)
  - `test/`: 104 images (77 annotated, 27 negative images; 102 total ground-truth defect boxes)
- **Class**: Single binary class `railway-gap` (class ID `0`)

### 2. Versioned Dataset Schema (`dataset_v2/`)
- Version: `2.1.0`
- Contains `data_v2.yaml` and `dataset_manifest.json`
- **Stage A**: Binary gap localization (identical to class `0` ground truth)
- **Stage B Taxonomy** (for future human-verified granular annotations):
  - `intentional_joint`: Valid expansion joint with fishplates
  - `abnormal_joint_gap`: Mechanically open gap beyond safe thermal envelope
  - `rail_fracture`: Transverse break in continuous welded rail
  - `surface_crack`: Spall, squat, wheel-burn crack
  - `other_track_defect`: Missing bolt, cracked tie plate
  - `uncertain`: Unverified gap awaiting inspector ground truth

---

## 📂 Repository Layout

```text
rail-wheel-crack-detection/
├── active_learning_queue/            # Active learning review subsystem
│   ├── pending_review/               # Ambiguous detection tasks awaiting inspector review
│   ├── verified_labels/              # Ground-truth verified annotations
│   └── tasks_manifest.json           # Triage audit trail and task registry
├── archive/                          # Archived experiments & non-essential checkpoints
│   ├── checkpoints/                  # Stored standalone weights (e.g., yolo26n.pt)
│   └── runs/                         # Superseded experiment runs
├── dataset/                          # Golden original Roboflow dataset (Preserved 100%)
│   ├── train/                        # 622 training images & labels
│   ├── valid/                        # 209 validation images & labels
│   ├── test/                         # 104 frozen test images & labels
│   └── data.yaml                     # YOLO dataset configuration
├── dataset_v2/                       # Versioned V2.1 dataset metadata
│   ├── data_v2.yaml                  # Stage A configuration
│   └── dataset_manifest.json         # Granular split metadata & taxonomy
├── pretrained weights/
│   └── best.pt                       # Fine-tuned baseline YOLOv8s checkpoint (Model A)
├── reports/                          # Comprehensive technical reports (Phases 1–9)
│   ├── 01_PROJECT_AUDIT.md           # Codebase, dependencies, and environment audit
│   ├── 02_DATASET_AUDIT.md           # Dataset distribution and label quality
│   ├── 03_LABEL_MIGRATION.md         # Stage A/B label migration architecture
│   ├── 04_VIEWPOINT_EXPERIMENTS.md   # Perspective and camera angle benchmark
│   ├── 05_MODEL_COMPARISON.md        # Comparative model evaluation report
│   ├── 06_ENVIRONMENTAL_ANALYSIS.md  # Environmental physics and thermal modeling
│   ├── 07_ACTIVE_LEARNING.md         # Continuous improvement and gatekeeper specs
│   ├── 08_FINAL_IMPLEMENTATION_REPORT.md # Master implementation verification
│   └── 09_INDEPENDENT_VALIDATION.md  # Independent engineering audit report
├── results/                          # Baseline training curves and confusion matrices
│   ├── confusion_matrix.png          # Baseline classification confusion matrix
│   ├── BoxPR_curve.png               # Baseline precision-recall curve
│   └── results.png                   # Baseline training progress curves
├── runs/                             # Organized training & benchmark runs
│   ├── analysis/                     # Dataset distribution sample visualizations
│   ├── v21/
│   │   ├── v21_yolov8n_finetune/     # Fine-tuned YOLOv8n run (Model E)
│   │   └── v21_yolov8s_augmented/    # Champion augmented YOLOv8s run (Model F)
│   └── v21_comparison_results.json   # Verified benchmark results JSON
├── static/
│   ├── css/style.css                 # Clean dark industrial UI stylesheet
│   ├── js/script.js                  # Frontend client logic, telemetry, and API handler
│   ├── results/                      # Runtime detection outputs (git-ignored)
│   └── uploads/                      # Runtime uploads (git-ignored)
├── templates/
│   └── index.html                    # Dashboard template with telemetry chips & modals
├── active_learning.py                # Active learning engine & safety gatekeeper
├── app.py                            # Production Flask web application & REST API
├── config.py                         # Centralized configuration constants
├── data_loader.py                    # Dataset loading and preprocessing utilities
├── dataset_analyzer.py               # Dataset geometry and resolution distribution analyzer
├── dataset_manager.py                # Dataset V2 restructuring utility
├── dataset_v2_builder.py             # Dataset V2 label builder utility
├── detect.py                         # Standalone CLI detection script
├── environment_analysis.py           # Optical environment & thermal expansion engine
├── evaluate.py                       # Standalone evaluation utilities
├── joint_assessment.py               # Two-stage neuro-symbolic joint decision engine
├── model.py                          # Model architecture definitions
├── model_comparison.py               # Multi-model benchmarking engine
├── requirements.txt                  # Production dependencies with detailed guide comments
├── test_trackscan_v2.py              # Automated test suite (21 automated tests)
├── trainer_v21.py                    # Enhanced V2.1 training pipeline with augmentations
└── viewpoint_analysis.py             # Perspective, angle, and blur analysis engine
```

---

## 🛠️ Installation & Environment Setup

### Prerequisites
- **Python**: 3.10 – 3.13
- **Operating System**: Windows, Linux, or macOS
- **Hardware**: CPU supported; NVIDIA GPU (CUDA) recommended for training

### 1. Clone & Setup Virtual Environment

```bash
# Clone the repository
git clone https://github.com/kartik6388k-tech/Railway-Crack-Detection.git
cd Railway-Crack-Detection

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# Windows (CMD):
venv\Scripts\activate.bat
# Linux / macOS:
source venv/bin/activate

# Upgrade pip and install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 2. (Optional) GPU Acceleration

```bash
# For NVIDIA GPU with CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## 🚀 Execution Guide & CLI Commands

### 1. Run the Flask Web Application

```bash
python app.py
```
Open your browser at **`http://127.0.0.1:5000`**. The dashboard provides interactive image upload, environmental telemetry sliders, real-time bounding box visualization, engineering decision badges, active learning inspector review, and model switching.

### 2. Standalone CLI Detection

```bash
# Run detection on a single image with default baseline weights
python detect.py --input "dataset/test/images/Image-072_jpg.rf.97b2a56484d158096aa94981fb275b5c.jpg"

# Run detection using the Champion Model F weights
python detect.py --input "dataset/test/images/Image-072_jpg.rf.97b2a56484d158096aa94981fb275b5c.jpg" --weights "runs/v21/v21_yolov8s_augmented/weights/best.pt" --conf 0.15

# Display result in OpenCV window
python detect.py --input "path/to/image.jpg" --show
```

### 3. Run Automated Test Suite (21 Tests)

```bash
# Run via pytest (recommended)
pytest test_trackscan_v2.py -v

# Or run via unittest
python -m unittest test_trackscan_v2.py -v
```

### 4. Train Models with Enhanced V2.1 Pipeline

```bash
# Train Model F (Augmented YOLOv8s fine-tuned from baseline checkpoint)
python trainer_v21.py --model-f-only --epochs 50 --batch 4

# Train Model E (YOLOv8n transfer learning)
python trainer_v21.py --model-e-only --epochs 30 --batch 4

# Train both models
python trainer_v21.py --epochs 50 --batch 4

# Re-evaluate baseline model on frozen test set
python trainer_v21.py --eval-baseline

# Force retrain (ignore cached results)
python trainer_v21.py --force-retrain --epochs 50 --batch 4
```

### 5. Run Model Comparison Benchmark

```bash
# Compare all models on the frozen test set
python model_comparison.py
```

### 6. Validate Environment & Physics Engines

```bash
# Validate optical environment and thermal expansion physics
python environment_analysis.py

# Validate viewpoint and camera perspective classification
python viewpoint_analysis.py

# Validate two-stage neuro-symbolic joint decision rules
python joint_assessment.py

# Verify active learning queue and safety gatekeeper
python active_learning.py
```

---

## 📡 REST API Reference

### `POST /api/predict`
Main inference endpoint combining YOLO detection and Stage 2 engineering assessment.

**Parameters (`multipart/form-data`)**:
| Parameter | Type | Required | Default | Description |
| :--- | :--- | :---: | :--- | :--- |
| `file` | File | ✅ | — | Track image file (max 50 MB) |
| `conf` | float | ❌ | `0.10` | Detection confidence threshold |
| `iou` | float | ❌ | `0.45` | IoU NMS threshold |
| `rail_temp` | float | ❌ | — | Rail temperature in °C from pyrometer |
| `ambient_temp` | float | ❌ | — | Ambient temperature in °C |
| `weather` | string | ❌ | `unknown` | `clear`, `overcast`, `rain`, `fog`, `snow` |
| `track_type` | string | ❌ | `jointed_track` | `jointed_track` or `continuous_welded_rail` |
| `px_per_mm` | float | ❌ | — | Optical calibration ratio |

**Sample JSON Response**:
```json
{
  "success": true,
  "image_filename": "track_scan_01.jpg",
  "result_image_url": "/results/track_scan_01_detected.jpg",
  "total_detections": 1,
  "model_used": "Model F: YOLOv8s Augmented",
  "detections": [
    {
      "box_id": 1,
      "class_id": 0,
      "class_name": "railway-gap",
      "confidence": 0.884,
      "box": [776, 926, 911, 1052]
    }
  ],
  "v2_assessment": {
    "primary_decision": "EXPECTED_JOINT_FEATURE",
    "safety_certification_status": "CONDITIONALLY_VERIFIED_BY_MODEL",
    "decision_rationale": "Mechanical fishplate cues detected and gap conforms to theoretical thermal limits.",
    "engineering_recommendation": "Normal joint status. Continue standard automated monitoring cycle.",
    "physical_gap_mm": 6.2,
    "expected_thermal_envelope_mm": [2.0, 11.0],
    "viewpoint": {
      "distance_category": "STANDARD_RANGE",
      "angle_category": "OBLIQUE_PITCH",
      "sharpness_score": 142.5
    },
    "environment": {
      "environmental_condition_tag": "NOMINAL_INSPECTION_CONDITIONS",
      "shadow_area_ratio": 0.045
    },
    "active_learning_queued": false
  }
}
```

### `GET /api/v2/models`
Returns performance metrics and latency benchmarks for all evaluated models (A–F).

### `POST /api/v2.1/switch-model`
Hot-swaps the active YOLO weights in server memory without restarting the Flask process.
- **Payload (`application/json`)**: `{"weights_path": "runs/v21/v21_yolov8s_augmented/weights/best.pt"}`

### `GET /api/v2/dataset-summary`
Returns partition statistics and pending active learning review counts.

### `POST /api/v2/review-action`
Enables authorized inspectors to certify or correct queued borderline detections:
- **Payload (`application/json`)**: `{"task_id": "task_xxx", "inspector_id": "ENG_01", "label": "intentional_joint", "notes": "Fishplate confirmed"}`

### `GET /health`
Health check verifying Flask uptime and active model loaded status.

### `GET /api/config`
Returns default configuration, model info, and upload constraints.

---

## 🧪 Technical Reports

The `reports/` directory contains 9 comprehensive technical reports documenting every phase of the project:

| Report | Phase | Description |
| :--- | :---: | :--- |
| `01_PROJECT_AUDIT.md` | 1 | Codebase structure, dependencies, and environment audit |
| `02_DATASET_AUDIT.md` | 2 | Dataset distribution, label quality, and class balance analysis |
| `03_LABEL_MIGRATION.md` | 3 | Stage A/B label migration architecture and taxonomy design |
| `04_VIEWPOINT_EXPERIMENTS.md` | 4 | Multi-angle perspective and camera viewpoint benchmarks |
| `05_MODEL_COMPARISON.md` | 5 | Comparative evaluation of Models A–F with frozen test metrics |
| `06_ENVIRONMENTAL_ANALYSIS.md` | 6 | Environmental physics, thermal modeling, and optical analysis |
| `07_ACTIVE_LEARNING.md` | 7 | Human-in-the-loop verification and gatekeeper specifications |
| `08_FINAL_IMPLEMENTATION_REPORT.md` | 8 | Master implementation verification and integration testing |
| `09_INDEPENDENT_VALIDATION.md` | 9 | Independent third-party engineering audit and sign-off |

---

## 🔧 Configuration

### Environment Variables
Copy `.env.example` to `.env` and configure:

```bash
cp .env.example .env
```

### Key Configuration Constants
Defined in `detect.py` and `app.py`:

| Constant | Default | Description |
| :--- | :--- | :--- |
| `DEFAULT_CONFIDENCE` | `0.10` | Minimum detection confidence threshold |
| `DEFAULT_IOU` | `0.45` | IoU threshold for NMS suppression |
| `DEFAULT_IMAGE_SIZE` | `960` | Inference image resolution (CLI) |
| `MAX_CONTENT_LENGTH` | `50 MB` | Maximum upload file size |

---

## 📜 License & Acknowledgments

- **Software**: Released under the [MIT License](LICENSE).
- **Dataset**: Provided courtesy of Roboflow Universe under the [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/) license.
- **Maintainer**: **[Kartik Kushwaha](https://github.com/kartik6388k-tech)**

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/your-feature`)
3. Commit your changes (`git commit -m 'Add your feature'`)
4. Push to the branch (`git push origin feature/your-feature`)
5. Open a Pull Request

---

<p align="center">
  Made with ❤️ for railway safety by <a href="https://github.com/kartik6388k-tech">Kartik Kushwaha</a>
</p>
