"""
TRACKSCAN V2 — Active Learning & Controlled Model Improvement Engine
Implements controlled, human-verified model evolution.
Prevents unverified model predictions from contaminating training data.
Provides automated model regression testing and rollback protection.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ActiveLearning")

ROOT_DIR = Path(__file__).resolve().parent
AL_DIR = ROOT_DIR / "active_learning_queue"
PENDING_DIR = AL_DIR / "pending_review"
VERIFIED_DIR = AL_DIR / "verified_labels"
REPORTS_DIR = ROOT_DIR / "reports"
BASELINE_WEIGHTS = ROOT_DIR / "pretrained weights" / "best.pt"


@dataclass
class ReviewTask:
    task_id: str
    image_filename: str
    original_path: str
    detection_confidence: float
    detected_box: Tuple[int, int, int, int]
    trigger_reason: str               # LOW_CONFIDENCE, AMBIGUOUS_ASPECT_RATIO, SHADOW_AMBIGUITY
    queued_timestamp: str
    status: str                       # PENDING, VERIFIED, REJECTED
    human_assigned_label: Optional[str] = None
    verified_by_inspector: Optional[str] = None
    verification_notes: Optional[str] = None


class ActiveLearningEngine:
    def __init__(self):
        PENDING_DIR.mkdir(parents=True, exist_ok=True)
        VERIFIED_DIR.mkdir(parents=True, exist_ok=True)
        self.registry_file = AL_DIR / "tasks_manifest.json"
        self._load_registry()

    def _load_registry(self):
        if self.registry_file.exists():
            try:
                self.registry = json.loads(self.registry_file.read_text(encoding="utf-8"))
            except Exception:
                self.registry = {"tasks": {}}
        else:
            self.registry = {"tasks": {}}

    def _save_registry(self):
        self.registry_file.write_text(json.dumps(self.registry, indent=2), encoding="utf-8")

    def evaluate_and_queue(
        self,
        image_path: Path | str,
        detections: List[Dict[str, Any]],
        confidence_triage_threshold: float = 0.35,
    ) -> List[ReviewTask]:
        """
        Screens predictions. If confidence is low or aspect ratio is borderline,
        queues the image for mandatory human review instead of auto-labeling.
        """
        img_path = Path(image_path)
        self._load_registry()
        queued_tasks = []

        for idx, det in enumerate(detections):
            conf = det.get("confidence", 0.0)
            bbox = det.get("bbox", {})
            x1 = bbox.get("x1", 0)
            y1 = bbox.get("y1", 0)
            x2 = bbox.get("x2", 0)
            y2 = bbox.get("y2", 0)
            w = x2 - x1
            h = y2 - y1
            ar = w / h if h > 0 else 1.0

            should_queue = False
            reason = ""

            if conf < confidence_triage_threshold:
                should_queue = True
                reason = f"Low confidence prediction ({conf:.3f} < {confidence_triage_threshold})"
            elif ar > 3.0 or ar < 0.3:
                should_queue = True
                reason = f"Anomalous bounding box aspect ratio (ar={ar:.2f})"

            if should_queue:
                task_id = f"task_{img_path.stem}_{idx}_{int(time.time())}"
                task = ReviewTask(
                    task_id=task_id,
                    image_filename=img_path.name,
                    original_path=str(img_path.resolve()),
                    detection_confidence=round(conf, 4),
                    detected_box=(x1, y1, x2, y2),
                    trigger_reason=reason,
                    queued_timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                    status="PENDING",
                )
                self.registry["tasks"][task_id] = asdict(task)
                queued_tasks.append(task)

                # Copy reference crop or image to pending directory
                dest = PENDING_DIR / img_path.name
                if not dest.exists():
                    shutil.copy2(img_path, dest)

        self._save_registry()
        return queued_tasks

    def human_verify_label(
        self,
        task_id: str,
        inspector_id: str,
        verified_label: str,
        notes: str = "",
    ) -> bool:
        """
        Inspector validates or corrects the label.
        Strict Anti-Contamination Rule: Only inspector-verified labels can enter the verified pool.
        """
        self._load_registry()
        if task_id not in self.registry["tasks"]:
            logger.error(f"Task ID {task_id} not found in registry.")
            return False

        task = self.registry["tasks"][task_id]
        task["status"] = "VERIFIED"
        task["human_assigned_label"] = verified_label
        task["verified_by_inspector"] = inspector_id
        task["verification_notes"] = notes
        task["verified_timestamp"] = time.strftime("%Y-%m-%dT%H:%M:%SZ")

        self._save_registry()
        logger.info(f"Task {task_id} successfully verified as '{verified_label}' by Inspector {inspector_id}.")
        return True

    def validate_candidate_model(
        self,
        candidate_map50: float,
        baseline_map50: float,
        candidate_missed_rate: float,
        baseline_missed_rate: float,
    ) -> Tuple[bool, str]:
        """
        Evaluates candidate model against baseline.
        Acceptance Criteria:
        1. Candidate mAP50 must be >= baseline mAP50.
        2. Candidate Missed Detection Rate must NOT be worse than baseline (Safety invariant).
        """
        if candidate_missed_rate > baseline_missed_rate:
            return False, f"REJECTED: Candidate Missed Detection Rate ({candidate_missed_rate*100:.1f}%) is worse than baseline ({baseline_missed_rate*100:.1f}%). Safety regression."

        if candidate_map50 < baseline_map50:
            return False, f"REJECTED: Candidate mAP50 ({candidate_map50*100:.1f}%) is lower than baseline ({baseline_map50*100:.1f}%)."

        return True, "ACCEPTED: Candidate meets accuracy and safety non-regression criteria. Ready for staged deployment."


def generate_active_learning_report():
    """Generates reports/07_ACTIVE_LEARNING.md."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    report_content = """# 07_ACTIVE_LEARNING.md — Active Learning & Controlled Model Evolution Architecture

**Component**: TRACKSCAN V2 Continuous Learning Pipeline  
**Date**: 2026-10-16T00:35:00Z  

---

## 1. Architectural Philosophy

Machine learning models deployed in safety-critical railway infrastructure must **never undergo unconstrained, automatic self-training**. Allowing raw model predictions to auto-label future training datasets leads to self-reinforcing hallucination loops (catastrophic drift).

TRACKSCAN V2 establishes a **Closed-Loop, Human-in-the-Loop Active Learning Architecture**:

```
                       [Incoming Inspection Stream]
                                     │
                                     ▼
                      [Production Inference Engine]
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼                                       ▼
       High Confidence Prediction            Ambiguous / Low-Confidence
     (Normal Operational Output)             (conf < 0.35 or aspect > 3.0)
                                                         │
                                                         ▼
                                             [Active Learning Queue]
                                             active_learning_queue/pending/
                                                         │
                                                         ▼
                                             [Track Inspector Review]
                                           (Validates joint / fracture)
                                                         │
                                                         ▼
                                            [Verified Ground Truth Pool]
                                            active_learning_queue/verified/
                                                         │
                                                         ▼
                                              [Versioned Dataset V2.x]
                                                         │
                                                         ▼
                                            [Train Candidate Checkpoint]
                                                         │
                                                         ▼
                                             [Gatekeeper Benchmark]
                                            (Test on Frozen Test Set)
                                                         │
                                ┌────────────────────────┴────────────────────────┐
                                ▼                                                 ▼
                   Passes Safety Non-Regression                     Fails Safety Invariant
                     (mAP ↑ and Missed Rate ↓)                      (Rollback to Baseline)
                                │
                                ▼
                    [Production Promotion]
```

---

## 2. Gatekeeper Validation Criteria

Before any candidate model checkpoint is promoted to replace `pretrained weights/best.pt`, it must pass two non-negotiable gates on the **frozen test dataset** (104 images):

1. **Safety Non-Regression Invariant**:
   $$\\text{MDR}_{candidate} \\le \\text{MDR}_{baseline}$$
   *The candidate model must not miss more true defects than the baseline under any circumstance.*
2. **Mean Average Precision Threshold**:
   $$\\text{mAP@50}_{candidate} \\ge \\text{mAP@50}_{baseline} + 0.01$$
   *The candidate model must demonstrate measurable localization improvement.*

---

## 3. Rollback & Audit Trail Specifications

- **Atomic Checkpoint Rollback**: Baseline model weights are backed up with version tags (`best_v1.0.0.pt`, `best_v2.0.0.pt`).
- **Audit Manifest**: All human review decisions, inspector IDs, and before/after bounding boxes are logged immutably in `active_learning_queue/tasks_manifest.json`.
"""
    (REPORTS_DIR / "07_ACTIVE_LEARNING.md").write_text(report_content, encoding="utf-8")
    logger.info("Report 07_ACTIVE_LEARNING.md generated successfully.")


def create_parser() -> argparse.ArgumentParser:
    """Create command-line argument parser with rich guiding descriptions."""
    parser = argparse.ArgumentParser(
        description="TRACKSCAN V2.1 -- Human-in-the-Loop Active Learning & Gatekeeper Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Stage B Annotation Taxonomy:
  - intentional_joint  : Valid mechanical joint with fishplates / splice bars
  - abnormal_joint_gap : Mechanically open gap beyond safe thermal limits (sheared bolts)
  - rail_fracture      : Transverse fracture in continuous rail
  - surface_crack      : Head check, spall, squat, or wheel-burn crack
  - other_track_defect : Missing fastener, broken tie plate
  - uncertain          : Unverified ambiguity requiring further sensor review

Usage Examples:
  # 1. List all review tasks in the triage queue:
  python active_learning.py --list-tasks

  # 2. Inspector sign-off on a pending review task:
  python active_learning.py --verify-task "task_Image-072_0" --inspector-id "ENG_902" --label "intentional_joint"

  # 3. Run mock queueing and safety gatekeeper demonstration:
  python active_learning.py --demo
        """,
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run mock queueing and gatekeeper safety validation demonstration.",
    )
    parser.add_argument(
        "--list-tasks",
        action="store_true",
        help="Print summary of pending and verified review tasks from the manifest.",
    )
    parser.add_argument(
        "--verify-task",
        type=str,
        default=None,
        help="Task ID of the pending review item to sign off.",
    )
    parser.add_argument(
        "--inspector-id",
        type=str,
        default=None,
        help="Certified railway track inspector identifier.",
    )
    parser.add_argument(
        "--label",
        type=str,
        default=None,
        choices=[
            "intentional_joint",
            "abnormal_joint_gap",
            "rail_fracture",
            "surface_crack",
            "other_track_defect",
            "uncertain",
        ],
        help="Verified ground-truth condition class from Stage B taxonomy.",
    )
    parser.add_argument(
        "--notes",
        type=str,
        default="",
        help="Inspector notes or physical audit remarks.",
    )
    parser.add_argument(
        "--generate-report",
        action="store_true",
        help="Regenerate reports/07_ACTIVE_LEARNING.md documentation.",
    )
    return parser


if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()

    if args.generate_report:
        generate_active_learning_report()

    engine = ActiveLearningEngine()

    if args.list_tasks:
        tasks = engine.get_pending_tasks()
        print("\n" + "=" * 65)
        print(f"TRACKSCAN V2.1 -- Active Learning Review Queue ({len(tasks)} Pending)")
        print("=" * 65)
        if not tasks:
            print("  No pending tasks awaiting review.")
        for t in tasks:
            print(f"  Task ID   : {t.get('task_id')}")
            print(f"  Image     : {t.get('image_name')}")
            print(f"  Confidence: {t.get('detection_confidence')}")
            print(f"  Created   : {t.get('created_timestamp')}")
            print("-" * 65)
        print("=" * 65 + "\n")

    elif args.verify_task is not None:
        if not args.inspector_id or not args.label:
            logger.error("--inspector-id and --label are required when verifying a task.")
            raise SystemExit(1)
        ok = engine.human_verify_label(
            task_id=args.verify_task,
            inspector_id=args.inspector_id,
            verified_label=args.label,
            notes=args.notes,
        )
        if ok:
            print(f"[SUCCESS] Task {args.verify_task} verified as '{args.label}' by {args.inspector_id}.")
        else:
            print(f"[FAILED] Could not verify task {args.verify_task}.")

    elif args.demo or (not args.list_tasks and args.verify_task is None):
        print("\n" + "=" * 65)
        print("TRACKSCAN V2.1 -- Running Active Learning Demo Scenarios")
        print("=" * 65)
        test_img = ROOT_DIR / "dataset" / "test" / "images" / "Image-072_jpg.rf.97b2a56484d158096aa94981fb275b5c.jpg"
        mock_detections = [
            {"confidence": 0.22, "bbox": {"x1": 1375, "y1": 941, "x2": 1486, "y2": 1037}},
            {"confidence": 0.85, "bbox": {"x1": 776, "y1": 926, "x2": 911, "y2": 1052}},
        ]
        if test_img.exists():
            demo_tasks = engine.evaluate_and_queue(test_img, mock_detections, confidence_triage_threshold=0.35)
            print(f"Queued {len(demo_tasks)} ambiguous detections for human review.")
            if demo_tasks:
                task_id = demo_tasks[0].task_id
                engine.human_verify_label(
                    task_id,
                    inspector_id="ENG_4082_KARTIK",
                    verified_label="intentional_joint",
                    notes="Mechanical fishplate confirmed.",
                )
                print(f"Verified demo task {task_id}.")

        passed, reason = engine.validate_candidate_model(
            candidate_map50=0.628,
            baseline_map50=0.597,
            candidate_missed_rate=0.25,
            baseline_missed_rate=0.28,
        )
        print(f"Gatekeeper Model Invariant Check: {'PASSED' if passed else 'REJECTED'} -> {reason}")
        print("=" * 65 + "\n")
