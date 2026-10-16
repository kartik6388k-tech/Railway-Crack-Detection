"""
TRACKSCAN V2.1 — Enhanced Training Pipeline
Trains and compares:
  - Model E: YOLOv8n fine-tuned on railway gap dataset (transfer learning)
  - Model F: YOLOv8s Augmented — fine-tuned FROM the domain-trained baseline
             (pretrained weights/best.pt), NOT from generic COCO weights.
             Uses environmental + multi-angle augmentations.

Uses the original dataset with absolute paths for reliable training.
Evaluates all models on the frozen test set for fair comparison.

Fixes vs previous version:
  - Model F now starts from BASELINE_WEIGHTS (domain-specific), not yolov8s.pt
  - GPU auto-detected; falls back to CPU when unavailable
  - Project paths corrected to avoid double runs/detect/runs/ nesting
  - Lower learning rate for fine-tuning from pretrained domain checkpoint
  - Epochs and patience driven by args, not hardcoded 5-epoch limit
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
BASELINE_WEIGHTS = ROOT_DIR / "pretrained weights" / "best.pt"
YOLOV8N_PRETRAINED = ROOT_DIR / "yolov8n.pt"
YOLOV8S_PRETRAINED = ROOT_DIR / "yolov8s.pt"

# Output run dirs (relative to ROOT_DIR to avoid Ultralytics double-nesting)
MODEL_E_RUN_NAME = "v21_yolov8n_finetune"
MODEL_F_RUN_NAME = "v21_yolov8s_augmented"
RUNS_PROJECT = str(ROOT_DIR / "runs" / "v21")


def get_device() -> str:
    """Auto-detect GPU; fall back to CPU."""
    try:
        import torch
        if torch.cuda.is_available():
            device = "0"  # first GPU
            print(f"[DEVICE] GPU detected: {torch.cuda.get_device_name(0)}")
            return device
    except ImportError:
        pass
    print("[DEVICE] No GPU detected — training on CPU")
    return "cpu"


def create_abs_yaml(dataset_dir: Path, output_path: Path) -> Path:
    """Create an absolute-path YAML file for Ultralytics training."""
    content = f"""# Auto-generated absolute-path dataset configuration
path: {dataset_dir.as_posix()}
train: train/images
val: valid/images
test: test/images

nc: 1
names:
  - railway-gap
"""
    output_path.write_text(content, encoding="utf-8")
    return output_path


def apply_environmental_augmentations(img_input: Path | list[Path], aug_dir: Path, max_per_image: int = 1):
    """
    Apply realistic environmental augmentations to training images.
    Creates augmented copies WITHOUT modifying originals.
    
    Augmentation types:
    - Shadow synthesis: Diagonal shadow bands simulating sunlight through structures
    - Rain simulation: Semi-transparent streaks
    - Brightness variation: Low-light and overexposed conditions
    - Motion blur: Simulating inspection vehicle movement
    """
    aug_dir.mkdir(parents=True, exist_ok=True)
    
    if isinstance(img_input, list):
        image_files = sorted(img_input)
    else:
        image_files = sorted([f for f in img_input.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"}])
    count = 0
    
    for img_path in image_files:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        h, w = img.shape[:2]
        augmentations_applied = []
        
        for aug_idx in range(max_per_image):
            aug_type = random.choice(["shadow", "rain", "low_light", "overexpose", "motion_blur"])
            aug_img = img.copy()
            
            if aug_type == "shadow":
                # Synthesize diagonal shadow band
                mask = np.ones((h, w), dtype=np.float32)
                angle = random.uniform(20, 70)
                band_width = random.randint(int(w * 0.1), int(w * 0.3))
                center_x = random.randint(0, w)
                shadow_intensity = random.uniform(0.3, 0.6)
                
                for y in range(h):
                    offset = int(y * np.tan(np.radians(angle)))
                    x_start = max(0, center_x + offset - band_width // 2)
                    x_end = min(w, center_x + offset + band_width // 2)
                    mask[y, x_start:x_end] = shadow_intensity
                
                aug_img = (aug_img.astype(np.float32) * mask[:, :, np.newaxis]).astype(np.uint8)
                augmentations_applied.append("shadow")
                
            elif aug_type == "rain":
                # Simulate rain streaks
                rain_layer = np.zeros_like(aug_img, dtype=np.uint8)
                num_drops = random.randint(100, 400)
                for _ in range(num_drops):
                    x = random.randint(0, w - 1)
                    y = random.randint(0, h - 1)
                    length = random.randint(10, 30)
                    cv2.line(rain_layer, (x, y), (x + random.randint(-2, 2), y + length),
                             (180, 180, 200), 1, cv2.LINE_AA)
                
                alpha = random.uniform(0.15, 0.35)
                aug_img = cv2.addWeighted(aug_img, 1.0, rain_layer, alpha, 0)
                augmentations_applied.append("rain")
                
            elif aug_type == "low_light":
                # Reduce overall brightness
                factor = random.uniform(0.25, 0.55)
                aug_img = np.clip(aug_img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
                augmentations_applied.append("low_light")
                
            elif aug_type == "overexpose":
                # Simulate sun glare / overexposure
                factor = random.uniform(1.4, 1.8)
                aug_img = np.clip(aug_img.astype(np.float32) * factor, 0, 255).astype(np.uint8)
                augmentations_applied.append("overexpose")
                
            elif aug_type == "motion_blur":
                # Directional motion blur
                kernel_size = random.choice([5, 7, 9])
                kernel = np.zeros((kernel_size, kernel_size))
                kernel[kernel_size // 2, :] = 1.0 / kernel_size
                aug_img = cv2.filter2D(aug_img, -1, kernel)
                augmentations_applied.append("motion_blur")
            
            # Save augmented image
            aug_name = f"{img_path.stem}_aug{aug_idx}_{aug_type}{img_path.suffix}"
            cv2.imwrite(str(aug_dir / aug_name), aug_img)
            count += 1
    
    return count


def prepare_augmented_dataset(base_dataset: Path, aug_dataset: Path):
    """
    Create augmented training dataset: original images + environmental augmentations.
    Validation and test sets remain untouched.
    """
    # Create augmented dataset directory structure
    for split in ["train", "valid", "test"]:
        for subdir in ["images", "labels"]:
            (aug_dataset / split / subdir).mkdir(parents=True, exist_ok=True)
    
    # Copy validation and test sets unchanged
    for split in ["valid", "test"]:
        for subdir in ["images", "labels"]:
            src = base_dataset / split / subdir
            dst = aug_dataset / split / subdir
            for f in src.iterdir():
                if f.is_file():
                    dest = dst / f.name
                    if not dest.exists():
                        import shutil
                        shutil.copy2(f, dest)
    
    # Copy original training images and labels
    import shutil
    train_img_src = base_dataset / "train" / "images"
    train_lbl_src = base_dataset / "train" / "labels"
    train_img_dst = aug_dataset / "train" / "images"
    train_lbl_dst = aug_dataset / "train" / "labels"
    
    for f in train_img_src.iterdir():
        if f.is_file():
            dest = train_img_dst / f.name
            if not dest.exists():
                shutil.copy2(f, dest)
    for f in train_lbl_src.iterdir():
        if f.is_file():
            dest = train_lbl_dst / f.name
            if not dest.exists():
                shutil.copy2(f, dest)
    
    # Generate environmental augmentations for annotated training images only
    annotated_imgs = []
    for f in sorted(train_img_src.iterdir()):
        if f.is_file() and f.suffix.lower() in {".jpg", ".jpeg", ".png"}:
            lbl = train_lbl_src / f"{f.stem}.txt"
            if lbl.exists() and lbl.stat().st_size > 0:
                lines = [l.strip() for l in lbl.read_text(encoding="utf-8").splitlines() if l.strip()]
                if lines:
                    annotated_imgs.append(f)
    
    aug_temp_dir = aug_dataset / "train" / "_aug_temp"
    num_augmented = apply_environmental_augmentations(annotated_imgs, aug_temp_dir, max_per_image=1)
    
    # Copy augmented images to training images dir and duplicate their labels
    for aug_img in aug_temp_dir.iterdir():
        if not aug_img.is_file():
            continue
        
        # Extract original stem (before _aug suffix)
        name_parts = aug_img.stem.split("_aug")
        if len(name_parts) < 2:
            continue
        original_stem = name_parts[0]
        
        # Copy augmented image
        shutil.copy2(aug_img, train_img_dst / aug_img.name)
        
        # Copy matching label (augmentation doesn't change bbox coordinates)
        orig_label = train_lbl_src / f"{original_stem}.txt"
        if orig_label.exists():
            shutil.copy2(orig_label, train_lbl_dst / f"{aug_img.stem}.txt")
    
    # Clean up temp
    shutil.rmtree(aug_temp_dir, ignore_errors=True)
    
    # Create YAML
    yaml_path = aug_dataset / "data_augmented.yaml"
    create_abs_yaml(aug_dataset, yaml_path)
    
    final_train = len(list((aug_dataset / "train" / "images").iterdir()))
    final_valid = len(list((aug_dataset / "valid" / "images").iterdir()))
    final_test = len(list((aug_dataset / "test" / "images").iterdir()))
    
    print(f"[AUGMENTED DATASET] Train: {final_train}, Valid: {final_valid}, Test: {final_test}")
    print(f"[AUGMENTED DATASET] {num_augmented} augmented images generated")
    
    return yaml_path


def train_model_e(data_yaml: Path, epochs: int = 50, batch: int = 4, imgsz: int = 640):
    """Train Model E: YOLOv8n fine-tuned on railway gap dataset."""
    from ultralytics import YOLO
    
    device = get_device()
    
    print("\n" + "=" * 60)
    print("Training Model E: YOLOv8n Fine-Tuned on Railway Gaps")
    print(f"  Weights: {YOLOV8N_PRETRAINED}")
    print(f"  Device:  {device}")
    print(f"  Epochs:  {epochs}  (patience=15)")
    print("=" * 60)
    
    model = YOLO(str(YOLOV8N_PRETRAINED))
    
    results = model.train(
        data=str(data_yaml),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=device,
        workers=0,
        seed=42,
        project=RUNS_PROJECT,
        name=MODEL_E_RUN_NAME,
        exist_ok=True,
        patience=15,
        # Conservative augmentation — preserve small gap features
        degrees=3.0,
        translate=0.1,
        scale=0.1,
        hsv_h=0.01,
        hsv_s=0.15,
        hsv_v=0.15,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.3,
        mixup=0.0,
    )
    
    run_dir = Path(model.trainer.save_dir) if hasattr(model, "trainer") and hasattr(model.trainer, "save_dir") else (
        ROOT_DIR / "runs" / "v21" / MODEL_E_RUN_NAME
    )
    best_weights = run_dir / "weights" / "best.pt"
    
    if best_weights.exists():
        print(f"[SUCCESS] Model E trained. Best weights: {best_weights}")
    else:
        print(f"[ERROR] Training failed to produce best.pt")
        return None
    
    # Evaluate on frozen test set
    best_model = YOLO(str(best_weights))
    print("\n[TEST] Evaluating Model E on frozen test set...")
    test_metrics = best_model.val(data=str(data_yaml), split="test", imgsz=imgsz, device=device)
    
    p = float(test_metrics.box.mp)
    r = float(test_metrics.box.mr)
    map50 = float(test_metrics.box.map50)
    map50_95 = float(test_metrics.box.map)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    
    results_dict = {
        "model": "Model E: YOLOv8n Fine-Tuned",
        "weights": str(best_weights),
        "epochs_trained": int(getattr(model.trainer, "epoch", epochs)) if hasattr(model, "trainer") else epochs,
        "imgsz": imgsz,
        "test_precision": round(p, 4),
        "test_recall": round(r, 4),
        "test_f1": round(f1, 4),
        "test_map50": round(map50, 4),
        "test_map50_95": round(map50_95, 4),
        "timestamp": datetime.datetime.now().isoformat(),
    }
    
    print(f"\n[RESULTS] Model E Test Metrics:")
    print(f"  Precision:  {p:.4f}")
    print(f"  Recall:     {r:.4f}")
    print(f"  F1 Score:   {f1:.4f}")
    print(f"  mAP@50:     {map50:.4f}")
    print(f"  mAP@50-95:  {map50_95:.4f}")
    
    return results_dict


def train_model_f(aug_yaml: Path, epochs: int = 50, batch: int = 4, imgsz: int = 640):
    """
    Train Model F: YOLOv8s Augmented — fine-tuned FROM the domain-trained baseline.

    Critical fix: uses BASELINE_WEIGHTS (pretrained weights/best.pt), NOT generic
    yolov8s.pt COCO weights. Starting from a domain checkpoint means the model
    already understands rail-gap features and only needs to learn environmental
    robustness — requiring far fewer epochs and producing much better results.

    Uses a lower learning rate (lr0=0.001) appropriate for fine-tuning vs
    training from scratch (lr0=0.01).
    """
    from ultralytics import YOLO
    
    device = get_device()
    
    print("\n" + "=" * 60)
    print("Training Model F: YOLOv8s Augmented (fine-tuned from domain baseline)")
    print(f"  Init weights: {BASELINE_WEIGHTS}  <-- domain-trained, NOT COCO")
    print(f"  Device:       {device}")
    print(f"  Epochs:       {epochs}  (patience=20)")
    print("=" * 60)
    
    if not BASELINE_WEIGHTS.exists():
        print(f"[ERROR] Baseline weights not found: {BASELINE_WEIGHTS}")
        print("        Cannot train Model F without the domain checkpoint.")
        return None
    
    # Load from domain-trained baseline, NOT from COCO weights
    model = YOLO(str(BASELINE_WEIGHTS))
    
    results = model.train(
        data=str(aug_yaml),
        imgsz=imgsz,
        epochs=epochs,
        batch=batch,
        device=device,
        workers=0,
        seed=42,
        project=RUNS_PROJECT,
        name=MODEL_F_RUN_NAME,
        exist_ok=True,
        patience=20,           # generous patience — fine-tuning plateaus slowly
        # Lower LR for fine-tuning from pretrained domain checkpoint
        lr0=0.001,             # 10x lower than from-scratch default (0.01)
        lrf=0.001,
        warmup_epochs=1.0,     # minimal warmup — already warmed up from baseline
        # Multi-angle, distance and perspective augmentations (Task 3)
        degrees=10.0,
        translate=0.15,
        scale=0.25,
        shear=2.5,
        perspective=0.0005,
        # Environmental variation (Task 4)
        hsv_h=0.02,
        hsv_s=0.3,
        hsv_v=0.3,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.5,
        mixup=0.0,
    )
    
    run_dir = (
        Path(model.trainer.save_dir)
        if hasattr(model, "trainer") and hasattr(model.trainer, "save_dir")
        else ROOT_DIR / "runs" / "v21" / MODEL_F_RUN_NAME
    )
    best_weights = run_dir / "weights" / "best.pt"
    
    if best_weights.exists():
        print(f"[SUCCESS] Model F trained. Best weights: {best_weights}")
    else:
        print(f"[ERROR] Training failed to produce best.pt at {best_weights}")
        return None
    
    # Evaluate on ORIGINAL frozen test set (not augmented test images)
    orig_yaml = ROOT_DIR / "dataset_abs.yaml"
    best_model = YOLO(str(best_weights))
    print("\n[TEST] Evaluating Model F on frozen test set...")
    test_metrics = best_model.val(data=str(orig_yaml), split="test", imgsz=imgsz, device=device)
    
    p = float(test_metrics.box.mp)
    r = float(test_metrics.box.mr)
    map50 = float(test_metrics.box.map50)
    map50_95 = float(test_metrics.box.map)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    
    results_dict = {
        "model": "Model F: YOLOv8s Augmented",
        "weights": str(best_weights),
        "init_from": "pretrained weights/best.pt (domain baseline)",
        "epochs_trained": int(getattr(model.trainer, "epoch", epochs)) if hasattr(model, "trainer") else epochs,
        "imgsz": imgsz,
        "test_precision": round(p, 4),
        "test_recall": round(r, 4),
        "test_f1": round(f1, 4),
        "test_map50": round(map50, 4),
        "test_map50_95": round(map50_95, 4),
        "timestamp": datetime.datetime.now().isoformat(),
    }
    
    print(f"\n[RESULTS] Model F Test Metrics:")
    print(f"  Precision:  {p:.4f}")
    print(f"  Recall:     {r:.4f}")
    print(f"  F1 Score:   {f1:.4f}")
    print(f"  mAP@50:     {map50:.4f}")
    print(f"  mAP@50-95:  {map50_95:.4f}")
    
    return results_dict


def evaluate_baseline_on_test(imgsz: int = 640):
    """Re-evaluate baseline Model A on frozen test set for fair comparison."""
    from ultralytics import YOLO
    
    device = get_device()
    
    print("\n" + "=" * 60)
    print("Re-evaluating Model A: Baseline YOLOv8s on Frozen Test Set")
    print(f"  Device: {device}  |  imgsz: {imgsz}")
    print("=" * 60)
    
    yaml_path = ROOT_DIR / "dataset_abs.yaml"
    model = YOLO(str(BASELINE_WEIGHTS))
    
    # Use same imgsz as candidate models for fair latency/accuracy comparison
    test_metrics = model.val(data=str(yaml_path), split="test", imgsz=imgsz, device=device)
    
    p = float(test_metrics.box.mp)
    r = float(test_metrics.box.mr)
    map50 = float(test_metrics.box.map50)
    map50_95 = float(test_metrics.box.map)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    
    results_dict = {
        "model": "Model A: Baseline YOLOv8s",
        "weights": str(BASELINE_WEIGHTS),
        "imgsz": imgsz,
        "test_precision": round(p, 4),
        "test_recall": round(r, 4),
        "test_f1": round(f1, 4),
        "test_map50": round(map50, 4),
        "test_map50_95": round(map50_95, 4),
        "status": "production_baseline",
        "timestamp": datetime.datetime.now().isoformat(),
    }
    
    print(f"\n[RESULTS] Model A Baseline Test Metrics:")
    print(f"  Precision:  {p:.4f}")
    print(f"  Recall:     {r:.4f}")
    print(f"  F1 Score:   {f1:.4f}")
    print(f"  mAP@50:     {map50:.4f}")
    print(f"  mAP@50-95:  {map50_95:.4f}")
    
    return results_dict


def gatekeeper_validation(baseline: dict, candidate: dict) -> dict:
    """
    Safety gatekeeper: Compare candidate against baseline.
    Candidate must not regress on missed detection rate.
    """
    b_recall = baseline.get("test_recall", 0)
    c_recall = candidate.get("test_recall", 0)
    b_map50 = baseline.get("test_map50", 0)
    c_map50 = candidate.get("test_map50", 0)
    
    b_missed = 1.0 - b_recall
    c_missed = 1.0 - c_recall
    
    passed = c_missed <= b_missed and c_map50 >= b_map50
    
    return {
        "candidate": candidate.get("model", "unknown"),
        "baseline_map50": b_map50,
        "candidate_map50": c_map50,
        "baseline_missed_rate": round(b_missed, 4),
        "candidate_missed_rate": round(c_missed, 4),
        "passed": passed,
        "verdict": "ACCEPTED" if passed else "REJECTED — Safety regression detected",
    }


def main():
    parser = argparse.ArgumentParser(description="TRACKSCAN V2.1 Enhanced Training Pipeline")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Max training epochs for each model (default: 50); early stopping uses patience")
    parser.add_argument("--batch", type=int, default=4, help="Batch size (default: 4)")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size (default: 640)")
    parser.add_argument("--skip-augmentation", action="store_true",
                        help="Reuse existing augmented dataset if present")
    parser.add_argument("--model-e-only", action="store_true", help="Train only Model E (YOLOv8n)")
    parser.add_argument("--model-f-only", action="store_true", help="Train only Model F (YOLOv8s augmented)")
    parser.add_argument("--eval-baseline", action="store_true", help="Re-evaluate baseline and save; skip training")
    parser.add_argument("--force-retrain", action="store_true",
                        help="Re-train models even if cached results exist")
    args = parser.parse_args()
    
    random.seed(42)
    np.random.seed(42)
    
    print("\n" + "=" * 60)
    print("TRACKSCAN V2.1 — Enhanced Training Pipeline")
    print(f"  Epochs: {args.epochs}  |  Batch: {args.batch}  |  imgsz: {args.imgsz}")
    print(f"  Baseline weights: {BASELINE_WEIGHTS}")
    print(f"  Runs project:     {RUNS_PROJECT}")
    print("=" * 60)
    
    results_path = ROOT_DIR / "runs" / "v21_comparison_results.json"
    results_map = {}
    if results_path.exists() and not args.force_retrain:
        try:
            for item in json.loads(results_path.read_text(encoding="utf-8")):
                results_map[item["model"]] = item
            print(f"[CACHE] Loaded {len(results_map)} cached model result(s) from {results_path}")
        except Exception as exc:
            print(f"[WARN] Could not parse cached results: {exc}")
    
    # Step 1: Evaluate or load baseline
    if "Model A: Baseline YOLOv8s" not in results_map or args.force_retrain:
        baseline = evaluate_baseline_on_test(imgsz=args.imgsz)
        results_map[baseline["model"]] = baseline
        # Persist immediately
        results_path.parent.mkdir(parents=True, exist_ok=True)
        results_path.write_text(json.dumps(list(results_map.values()), indent=2), encoding="utf-8")
    else:
        baseline = results_map["Model A: Baseline YOLOv8s"]
        print(f"[CACHE] Using cached Model A: mAP@50={baseline.get('test_map50', 'N/A')}")
    
    if args.eval_baseline:
        print("\n[DONE] Baseline-only evaluation complete.")
        return
    
    orig_yaml = ROOT_DIR / "dataset_abs.yaml"
    
    # Step 2: Train Model E (YOLOv8n fine-tuned from COCO)
    if not args.model_f_only:
        e_cached = results_map.get("Model E: YOLOv8n Fine-Tuned", {})
        e_weights_path = (
            ROOT_DIR / "runs" / "v21" / MODEL_E_RUN_NAME / "weights" / "best.pt"
        )
        should_train_e = args.force_retrain or ("test_map50" not in e_cached) or not e_weights_path.exists()
        
        if should_train_e:
            model_e = train_model_e(orig_yaml, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz)
            if model_e:
                results_map[model_e["model"]] = model_e
                gate_e = gatekeeper_validation(baseline, model_e)
                print(f"\n[GATEKEEPER] Model E: {gate_e['verdict']}")
                results_path.write_text(json.dumps(list(results_map.values()), indent=2), encoding="utf-8")
        else:
            print(f"[CACHE] Skipping Model E training (cached mAP@50={e_cached.get('test_map50', 'N/A')})")
            print(f"        Pass --force-retrain to retrain.")
    
    # Step 3: Prepare augmented dataset and train Model F (from BASELINE, not COCO)
    if not args.model_e_only:
        aug_dataset = ROOT_DIR / "dataset_augmented"
        aug_yaml = aug_dataset / "data_augmented.yaml"
        
        if not args.skip_augmentation or not aug_yaml.exists():
            print("\n[AUGMENT] Preparing environmentally augmented training dataset...")
            aug_yaml = prepare_augmented_dataset(DATASET_DIR, aug_dataset)
        else:
            print(f"[AUGMENT] Reusing existing augmented dataset: {aug_yaml}")
        
        f_cached = results_map.get("Model F: YOLOv8s Augmented", {})
        f_weights_path = (
            ROOT_DIR / "runs" / "v21" / MODEL_F_RUN_NAME / "weights" / "best.pt"
        )
        should_train_f = args.force_retrain or ("test_map50" not in f_cached) or not f_weights_path.exists()
        
        # Always retrain Model F if previous run had pathologically bad results
        if not args.force_retrain and f_cached.get("test_map50", 1.0) < 0.05:
            print(f"[WARN] Cached Model F mAP@50={f_cached.get('test_map50')} — re-training due to bad prior run")
            should_train_f = True
        
        if should_train_f:
            model_f = train_model_f(aug_yaml, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz)
            if model_f:
                results_map[model_f["model"]] = model_f
                gate_f = gatekeeper_validation(baseline, model_f)
                print(f"\n[GATEKEEPER] Model F: {gate_f['verdict']}")
                results_path.write_text(json.dumps(list(results_map.values()), indent=2), encoding="utf-8")
        else:
            print(f"[CACHE] Skipping Model F training (cached mAP@50={f_cached.get('test_map50', 'N/A')})")
            print(f"        Pass --force-retrain to retrain.")
    
    # Final save
    all_results = list(results_map.values())
    results_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    print(f"\n[SAVED] All results: {results_path}")
    print("\n" + "=" * 60)
    print("FINAL COMPARISON")
    print(f"{'Model':<40} {'mAP@50':>8} {'Recall':>8} {'F1':>8}")
    print("-" * 68)
    for r in sorted(all_results, key=lambda x: x.get("test_map50", 0), reverse=True):
        print(f"{r.get('model','?'):<40} {r.get('test_map50',0):>8.4f} "
              f"{r.get('test_recall',0):>8.4f} {r.get('test_f1',0):>8.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
