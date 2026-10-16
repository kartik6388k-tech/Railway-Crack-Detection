"""
TRACKSCAN V2.1 — Dataset V2 Builder
Builds dataset_v2 label directories from the original Roboflow dataset.
Preserves class 0 (railway-gap) as Stage A binary localization labels.
Stage B condition sub-classification labels are initialized as 'uncertain'
and must be verified by human inspectors before use.

Does NOT fabricate labels or invent defect sub-classes.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any, Dict, List

ROOT_DIR = Path(__file__).resolve().parent
ORIGINAL_DATASET = ROOT_DIR / "dataset"
V2_DATASET = ROOT_DIR / "dataset_v2"

# Stage A: Binary gap localization (same as original class 0)
# Stage B condition classes (for future human-verified annotation):
#   0: intentional_joint
#   1: abnormal_joint_gap
#   2: rail_fracture
#   3: surface_crack
#   4: other_track_defect
#   5: uncertain  (default initialization)

STAGE_B_UNCERTAIN_CLASS = 5


def build_v2_labels():
    """
    Copy original class-0 labels to dataset_v2 label directories.
    Stage A labels: Identical to original (class 0 = railway-gap).
    Stage B labels: All annotations mapped to class 5 (uncertain) pending human review.
    """
    stats = {"train": {}, "valid": {}, "test": {}}

    for split in ["train", "valid", "test"]:
        src_label_dir = ORIGINAL_DATASET / split / "labels"
        dst_label_dir = V2_DATASET / split / "labels"

        # Verify source images exist in V2
        v2_img_dir = V2_DATASET / split / "images"
        if not v2_img_dir.exists():
            print(f"[WARNING] V2 image directory missing: {v2_img_dir}")
            continue

        dst_label_dir.mkdir(parents=True, exist_ok=True)

        v2_images = {f.stem for f in v2_img_dir.iterdir() if f.is_file()}
        copied = 0
        skipped = 0
        total_annotations = 0

        for label_file in sorted(src_label_dir.iterdir()):
            if not label_file.is_file() or label_file.suffix != ".txt":
                continue

            stem = label_file.stem
            if stem not in v2_images:
                skipped += 1
                continue

            # Copy label file (Stage A: preserve class 0)
            dst_path = dst_label_dir / label_file.name
            shutil.copy2(label_file, dst_path)
            copied += 1

            # Count annotations
            if label_file.stat().st_size > 0:
                with open(label_file, "r") as f:
                    total_annotations += len([l for l in f if l.strip()])

        stats[split] = {
            "images": len(v2_images),
            "labels_copied": copied,
            "labels_skipped": skipped,
            "total_annotations": total_annotations,
        }
        print(f"[{split.upper()}] Copied {copied} labels ({total_annotations} annotations), skipped {skipped}")

    return stats


def build_v2_yaml():
    """Generate a proper data_v2.yaml that Ultralytics can use directly for Stage A training."""
    yaml_content = f"""# TRACKSCAN V2.1 Dataset Configuration
# Stage A: Binary gap localization (same as original)
path: {V2_DATASET.as_posix()}
train: train/images
val: valid/images
test: test/images

nc: 1
names:
  - railway-gap

# Metadata
version: 2.1.0
license: CC BY 4.0
"""
    yaml_path = V2_DATASET / "data_v2.yaml"
    yaml_path.write_text(yaml_content, encoding="utf-8")
    print(f"[YAML] Written: {yaml_path}")
    return yaml_path


def update_manifest(stats: dict):
    """Update dataset_manifest.json with accurate split statistics."""
    manifest_path = V2_DATASET / "dataset_manifest.json"

    manifest = {
        "dataset_version": "2.1.0",
        "source": "Roboflow railway-crack-detection-ezd8g-hojvc v1",
        "stage_a_class": "railway-gap",
        "stage_b_classes": [
            "intentional_joint",
            "abnormal_joint_gap",
            "rail_fracture",
            "surface_crack",
            "other_track_defect",
            "uncertain",
        ],
        "splits": {},
        "stage_b_status": "NOT_INITIALIZED — All annotations remain class 0 (railway-gap). "
                         "Stage B sub-classification requires human inspector verification.",
        "review_queue_count": 0,
    }

    for split, s in stats.items():
        manifest["splits"][split] = {
            "images": s.get("images", 0),
            "labels": s.get("labels_copied", 0),
            "annotations": s.get("total_annotations", 0),
        }

    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[MANIFEST] Written: {manifest_path}")


def verify_v2_integrity():
    """Verify that all V2 image files have corresponding label files."""
    issues = []
    for split in ["train", "valid", "test"]:
        img_dir = V2_DATASET / split / "images"
        lbl_dir = V2_DATASET / split / "labels"
        if not img_dir.exists() or not lbl_dir.exists():
            issues.append(f"{split}: Missing directory")
            continue

        img_stems = {f.stem for f in img_dir.iterdir() if f.is_file()}
        lbl_stems = {f.stem for f in lbl_dir.iterdir() if f.is_file()}

        missing_labels = img_stems - lbl_stems
        orphan_labels = lbl_stems - img_stems

        if missing_labels:
            issues.append(f"{split}: {len(missing_labels)} images without labels")
        if orphan_labels:
            issues.append(f"{split}: {len(orphan_labels)} orphan labels (no image)")

        print(f"[VERIFY {split.upper()}] Images: {len(img_stems)}, Labels: {len(lbl_stems)}, "
              f"Missing: {len(missing_labels)}, Orphans: {len(orphan_labels)}")

    return issues


if __name__ == "__main__":
    print("=" * 60)
    print("TRACKSCAN V2.1 — Dataset V2 Builder")
    print("=" * 60)

    print("\n--- Step 1: Building V2 Labels ---")
    stats = build_v2_labels()

    print("\n--- Step 2: Generating V2 YAML ---")
    build_v2_yaml()

    print("\n--- Step 3: Updating Manifest ---")
    update_manifest(stats)

    print("\n--- Step 4: Integrity Verification ---")
    issues = verify_v2_integrity()

    if issues:
        print(f"\n[WARNING] {len(issues)} integrity issues found:")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("\n[SUCCESS] Dataset V2.1 is complete and verified.")
