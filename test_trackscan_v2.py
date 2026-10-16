"""
TRACKSCAN V2 — Automated Verification & Regression Test Suite
Validates Code, Datasets, Model Inference, Railway Engineering Rules, and Flask REST APIs.
"""

from __future__ import annotations

import io
import json
import unittest
from pathlib import Path

import cv2
import numpy as np

# System under test
from app import app
from active_learning import ActiveLearningEngine
from environment_analysis import EnvironmentalTelemetry, assess_visual_environment, compute_theoretical_rail_movement
from joint_assessment import (
    RailwayJointAssessmentEngine,
    VisualDetectionCrop,
    EXPECTED_JOINT_FEATURE,
    SUSPECTED_ABNORMAL_GAP,
    SUSPECTED_RAIL_FRACTURE,
    INSUFFICIENT_EVIDENCE,
    MANUAL_REVIEW_REQUIRED,
)
from viewpoint_analysis import classify_image_viewpoint

ROOT_DIR = Path(__file__).resolve().parent
DATASET_DIR = ROOT_DIR / "dataset"
DATASET_V2_DIR = ROOT_DIR / "dataset_v2"
TEST_IMG = DATASET_DIR / "test" / "images" / "Image-072_jpg.rf.97b2a56484d158096aa94981fb275b5c.jpg"


class TestDatasetAndTaxonomy(unittest.TestCase):
    """Phase 3 & 10: Dataset structure, coordinates, and versioning tests."""

    def test_original_dataset_presence(self):
        self.assertTrue(DATASET_DIR.exists(), "Original dataset directory must exist.")
        self.assertTrue((DATASET_DIR / "data.yaml").exists(), "Original data.yaml must exist.")
        for split in ["train", "valid", "test"]:
            self.assertTrue((DATASET_DIR / split / "images").exists(), f"{split}/images missing")
            self.assertTrue((DATASET_DIR / split / "labels").exists(), f"{split}/labels missing")

    def test_dataset_v2_structure(self):
        self.assertTrue(DATASET_V2_DIR.exists(), "dataset_v2/ must exist.")
        self.assertTrue((DATASET_V2_DIR / "data_v2.yaml").exists(), "data_v2.yaml must exist.")
        self.assertTrue((DATASET_V2_DIR / "dataset_manifest.json").exists(), "dataset_manifest.json must exist.")
        manifest = json.loads((DATASET_V2_DIR / "dataset_manifest.json").read_text(encoding="utf-8"))
        self.assertIn(manifest["dataset_version"], ["2.0.0-rc1", "2.1.0"])
        stage_b_key = "taxonomy" if "taxonomy" in manifest else "stage_b_classes"
        stage_b = manifest.get("taxonomy", {}).get("stage_b") or manifest.get("stage_b_classes", [])
        self.assertEqual(stage_b, [
            "intentional_joint",
            "abnormal_joint_gap",
            "rail_fracture",
            "surface_crack",
            "other_track_defect",
            "uncertain",
        ])

    def test_dataset_v2_labels_exist(self):
        """V2.1 fix: Verify dataset_v2 has actual label files."""
        for split in ["train", "valid", "test"]:
            lbl_dir = DATASET_V2_DIR / split / "labels"
            self.assertTrue(lbl_dir.exists(), f"dataset_v2/{split}/labels must exist")
            label_count = len(list(lbl_dir.glob("*.txt")))
            self.assertGreater(label_count, 0, f"dataset_v2/{split}/labels must not be empty")

    def test_yolo_annotation_coordinate_bounds(self):
        """Ensure all bounding boxes satisfy 0.0 <= coord <= 1.0."""
        for split in ["train", "valid", "test"]:
            lbl_dir = DATASET_DIR / split / "labels"
            for lbl_file in lbl_dir.glob("*.txt"):
                if lbl_file.stat().st_size == 0:
                    continue
                lines = [l.strip() for l in lbl_file.read_text(encoding="utf-8").splitlines() if l.strip()]
                for line in lines:
                    parts = line.split()
                    self.assertEqual(len(parts), 5, f"Malformed YOLO line in {lbl_file.name}")
                    cls_id, xc, yc, w, h = int(parts[0]), float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
                    self.assertEqual(cls_id, 0, f"Unexpected class_id in {lbl_file.name}")
                    self.assertTrue(0.0 <= xc <= 1.0, f"xc out of bounds in {lbl_file.name}")
                    self.assertTrue(0.0 <= yc <= 1.0, f"yc out of bounds in {lbl_file.name}")
                    self.assertTrue(w > 0.0, f"width must be > 0 in {lbl_file.name}")
                    self.assertTrue(h > 0.0, f"height must be > 0 in {lbl_file.name}")


class TestEnvironmentalAndPhysicsEngine(unittest.TestCase):
    """Phase 6: Thermal expansion modeling and optical assessment."""

    def test_visual_environment_assessment(self):
        self.assertTrue(TEST_IMG.exists(), "Sample test image must exist.")
        assessment = assess_visual_environment(TEST_IMG)
        self.assertGreater(assessment.mean_luminance, 0)
        self.assertGreater(assessment.contrast_std, 0)
        self.assertGreaterEqual(assessment.shadow_area_ratio, 0.0)
        self.assertLessEqual(assessment.shadow_area_ratio, 1.0)
        self.assertIn(assessment.environmental_condition_tag, [
            "NOMINAL_INSPECTION_CONDITIONS",
            "HARSH_SUN_STRONG_SHADOWS",
            "LOW_LIGHT_POOR_VISIBILITY",
            "WET_SURFACE_OR_SUN_GLARE",
            "MOTION_BLUR_OR_DEFOCUS",
        ])

    def test_thermal_expansion_physics_calculation(self):
        # Neutral Temp (30°C) -> Delta L = 0, Expected gap = 6.0 mm
        neutral_res = compute_theoretical_rail_movement(EnvironmentalTelemetry(rail_temperature_c=30.0))
        self.assertEqual(neutral_res["status"], "CALCULATED_THEORETICAL")
        self.assertAlmostEqual(neutral_res["delta_l_mm"], 0.0, places=1)
        self.assertAlmostEqual(neutral_res["expected_thermal_gap_mm"], 6.0, places=1)

        # Cold Winter (-10°C) -> Rail contracts, gap opens up
        cold_res = compute_theoretical_rail_movement(EnvironmentalTelemetry(rail_temperature_c=-10.0))
        self.assertLess(cold_res["delta_l_mm"], 0.0)
        self.assertGreater(cold_res["expected_thermal_gap_mm"], 6.0)

        # Hot Summer (+55°C) -> Rail expands, gap closes
        hot_res = compute_theoretical_rail_movement(EnvironmentalTelemetry(rail_temperature_c=55.0))
        self.assertGreater(hot_res["delta_l_mm"], 0.0)
        self.assertLessEqual(hot_res["expected_thermal_gap_mm"], 1.0)

    def test_missing_temperature_telemetry(self):
        no_temp_res = compute_theoretical_rail_movement(EnvironmentalTelemetry(rail_temperature_c=None))
        self.assertEqual(no_temp_res["status"], "UNAVAILABLE")
        self.assertIsNone(no_temp_res["delta_l_mm"])


class TestJointAssessmentDecisions(unittest.TestCase):
    """Phase 7: Two-stage neuro-symbolic decision logic and safety invariants."""

    def setUp(self):
        self.engine = RailwayJointAssessmentEngine(default_px_per_mm=10.0)

    def test_case_1_continuous_rail_fracture(self):
        """Gap on continuous track without fishplates must trigger SUSPECTED_RAIL_FRACTURE."""
        crop = VisualDetectionCrop(
            box_id=1,
            confidence=0.85,
            bbox_xyxy=(100, 100, 200, 180),
            aspect_ratio=1.25,
            has_fishplate_cues=False,
            is_transverse_perpendicular=True,
            crop_sharpness=120.0,
            detected_class="railway-gap",
        )
        decision = self.engine.stage_2_context_assessment(crop, EnvironmentalTelemetry(rail_temperature_c=25.0))
        self.assertEqual(decision.primary_decision, SUSPECTED_RAIL_FRACTURE)
        self.assertEqual(decision.safety_certification_status, "NOT_CERTIFIED")
        self.assertIn("IMMEDIATE SAFETY ALERT", decision.engineering_recommendation)

    def test_case_2_nominal_thermal_joint(self):
        """Fishplated joint within thermal tolerance must trigger EXPECTED_JOINT_FEATURE."""
        # Gap is 60px / 10px_per_mm = 6.0 mm. At 30°C, theoretical range is [2.0, 11.0] mm.
        crop = VisualDetectionCrop(
            box_id=2,
            confidence=0.90,
            bbox_xyxy=(100, 100, 160, 200),
            aspect_ratio=0.6,
            has_fishplate_cues=True,
            is_transverse_perpendicular=True,
            crop_sharpness=150.0,
            detected_class="railway-gap",
        )
        decision = self.engine.stage_2_context_assessment(crop, EnvironmentalTelemetry(rail_temperature_c=30.0))
        self.assertEqual(decision.primary_decision, EXPECTED_JOINT_FEATURE)
        self.assertEqual(decision.safety_certification_status, "CONDITIONALLY_VERIFIED_BY_MODEL")
        self.assertEqual(decision.physical_gap_mm, 6.0)

    def test_case_3_abnormal_excessive_joint_gap(self):
        """Joint gap exceeding thermal allowance must trigger SUSPECTED_ABNORMAL_GAP."""
        # Gap is 190px / 10px_per_mm = 19.0 mm (severely over-expanded for summer)
        crop = VisualDetectionCrop(
            box_id=3,
            confidence=0.90,
            bbox_xyxy=(100, 100, 290, 200),
            aspect_ratio=1.9,
            has_fishplate_cues=True,
            is_transverse_perpendicular=True,
            crop_sharpness=150.0,
            detected_class="railway-gap",
        )
        decision = self.engine.stage_2_context_assessment(crop, EnvironmentalTelemetry(rail_temperature_c=45.0))
        self.assertEqual(decision.primary_decision, SUSPECTED_ABNORMAL_GAP)
        self.assertIn("bolt shear", decision.decision_rationale.lower())

    def test_case_4_missing_sensor_data(self):
        """When temperature is missing, engine must NOT certify safety; outputs MANUAL_REVIEW_REQUIRED."""
        crop = VisualDetectionCrop(
            box_id=4,
            confidence=0.85,
            bbox_xyxy=(100, 100, 160, 200),
            aspect_ratio=0.6,
            has_fishplate_cues=True,
            is_transverse_perpendicular=True,
            crop_sharpness=150.0,
            detected_class="railway-gap",
        )
        decision = self.engine.stage_2_context_assessment(crop, EnvironmentalTelemetry(rail_temperature_c=None))
        self.assertEqual(decision.primary_decision, MANUAL_REVIEW_REQUIRED)
        self.assertEqual(decision.safety_certification_status, "NOT_CERTIFIED")
        self.assertIn("Continuous rail temperature pyrometer reading missing", decision.missing_prerequisites)


class TestActiveLearningPipeline(unittest.TestCase):
    """Phase 8: Active learning queueing and candidate validation invariants."""

    def setUp(self):
        self.al = ActiveLearningEngine()

    def test_triage_queue_and_human_verification(self):
        sample_dets = [{"confidence": 0.21, "bbox": {"x1": 50, "y1": 50, "x2": 150, "y2": 150}}]
        tasks = self.al.evaluate_and_queue(TEST_IMG, sample_dets, confidence_triage_threshold=0.35)
        self.assertGreaterEqual(len(tasks), 1)

        task_id = tasks[0].task_id
        success = self.al.human_verify_label(task_id, "TEST_INSPECTOR", "intentional_joint", "Verified in unit test.")
        self.assertTrue(success)
        self.assertEqual(self.al.registry["tasks"][task_id]["status"], "VERIFIED")

    def test_candidate_gatekeeper_safety_invariant(self):
        # Case A: Safety regression (missed rate increases from 25% to 32%) -> MUST BE REJECTED
        accepted, msg = self.al.validate_candidate_model(
            candidate_map50=0.68,
            baseline_map50=0.60,
            candidate_missed_rate=0.32,
            baseline_missed_rate=0.25,
        )
        self.assertFalse(accepted)
        self.assertIn("Safety regression", msg)

        # Case B: Safety improved or preserved -> ACCEPTED
        accepted, msg = self.al.validate_candidate_model(
            candidate_map50=0.65,
            baseline_map50=0.60,
            candidate_missed_rate=0.22,
            baseline_missed_rate=0.25,
        )
        self.assertTrue(accepted)


class TestFlaskAPIEndpoints(unittest.TestCase):
    """Phase 9: Flask REST API and UI integration tests."""

    def setUp(self):
        app.config["TESTING"] = True
        self.client = app.test_client()

    def test_get_index(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"TRACKSCAN", res.data)

    def test_get_health(self):
        res = self.client.get("/health")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertEqual(data["status"], "ok")

    def test_get_config(self):
        res = self.client.get("/api/config")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("defaults", data)
        self.assertIn("model", data)

    def test_get_v2_models_benchmark(self):
        res = self.client.get("/api/v2/models")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("models", data)
        self.assertGreaterEqual(len(data["models"]), 4, "Must have at least 4 base models")

    def test_get_v2_dataset_summary(self):
        res = self.client.get("/api/v2/dataset-summary")
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertIn("dataset_version", data)

    def test_post_predict_valid_image(self):
        self.assertTrue(TEST_IMG.exists())
        with open(TEST_IMG, "rb") as f:
            img_bytes = f.read()

        data = {
            "file": (io.BytesIO(img_bytes), TEST_IMG.name),
            "conf": "0.10",
            "iou": "0.45",
            "rail_temp": "30.0",
            "ambient_temp": "25.0",
            "weather": "clear",
            "track_type": "jointed_track",
            "px_per_mm": "10.0",
        }
        res = self.client.post("/api/predict", data=data, content_type="multipart/form-data")
        self.assertEqual(res.status_code, 200)
        json_data = res.get_json()
        self.assertTrue(json_data["success"])
        self.assertIn("detections", json_data)
        self.assertIn("v2_assessment", json_data)
        self.assertIn("primary_decision", json_data["v2_assessment"])
        self.assertIn("viewpoint", json_data["v2_assessment"])
        self.assertIn("environment", json_data["v2_assessment"])

    def test_post_review_action_endpoint(self):
        # Queue a sample task first
        from active_learning import ActiveLearningEngine
        al = ActiveLearningEngine()
        sample_dets = [{"confidence": 0.20, "bbox": {"x1": 50, "y1": 50, "x2": 150, "y2": 150}}]
        tasks = al.evaluate_and_queue(TEST_IMG, sample_dets, confidence_triage_threshold=0.35)
        self.assertGreaterEqual(len(tasks), 1)

        task_id = tasks[0].task_id
        res = self.client.post("/api/v2/review-action", json={
            "task_id": task_id,
            "inspector_id": "INSPECTOR_TEST",
            "label": "intentional_joint",
            "notes": "Verified in test",
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data.get("success"))

    def test_post_switch_model_endpoint(self):
        # Test switching to existing baseline weights
        baseline_path = ROOT_DIR / "pretrained weights" / "best.pt"
        res = self.client.post("/api/v2.1/switch-model", json={
            "weights_path": str(baseline_path),
        })
        self.assertEqual(res.status_code, 200)
        data = res.get_json()
        self.assertTrue(data.get("success"))

        # Test switching to nonexistent weights returns 404
        res_bad = self.client.post("/api/v2.1/switch-model", json={
            "weights_path": "nonexistent/model.pt",
        })
        self.assertEqual(res_bad.status_code, 404)


if __name__ == "__main__":
    unittest.main()
