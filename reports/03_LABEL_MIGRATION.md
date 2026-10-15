# 03_LABEL_MIGRATION.md — TRACKSCAN V2 Label Restructuring & Triage Architecture

**Target Schema**: Two-Stage Inspection (Stage A: Binary Localization / Stage B: Condition Classification)  
**Migration Date**: 2026-10-16T00:25:00Z  
**Dataset Version**: 2.0.0-rc1  

---

## 1. Architectural Motivation

The v1 model operates on an oversimplified single class: `railway-gap`. This leads to two critical operational failures:
1. **False Alarms**: Normal intentional expansion joints are flagged as hazardous defects.
2. **Under-Reporting**: Dangerous fractures without fishplates are given the same generic label as healthy expansion gaps.

TRACKSCAN V2 establishes a **Two-Stage Inspection Schema**:

```
Stage A (Localization):
  └── railway-gap (All visible gap regions)

Stage B (Classification):
  ├── intentional_joint      (Fishplated joint within nominal thermal limits)
  ├── abnormal_joint_gap    (Mechanical joint exceeding allowable gap)
  ├── rail_fracture         (Transverse track fracture in continuous rail)
  ├── surface_crack         (Head checks, squats, spalling, wheel burns)
  ├── other_track_defect    (Missing fasteners, damaged tie plates)
  └── uncertain             (Queued for engineering verification)
```

---

## 2. Migration Protocol & Anti-Fabrication Safeguards

> [!IMPORTANT]
> **Strict Anti-Fabrication Policy**:
> In compliance with engineering standards, raw `railway-gap` annotations were **NOT** arbitrarily converted to `intentional_joint` or `rail_fracture` without physical ground-truth records.
> All 944 annotations have been initialized as **`uncertain`** (Class ID: 5) with visual cue heuristics stored in `dataset_v2/dataset_manifest.json`.

### Triage Queue Statistics:
- **Total BBoxes in Triage**: 944
- **Stage A Dataset**: Located at `dataset_v2/*/labels_stage_a/` (100% backward compatible with YOLOv8 baseline)
- **Stage B Dataset**: Located at `dataset_v2/*/labels_stage_b/` (Multi-class with uncertain default)
- **Manifest**: `dataset_v2/dataset_manifest.json`

---

## 3. Human-in-the-Loop Annotation Review Workflow

1. **Step 1**: Load `dataset_v2/dataset_manifest.json` into the TRACKSCAN active-learning triage dashboard.
2. **Step 2**: Track maintenance inspectors inspect flagged crops and verify fishplate/bolt presence.
3. **Step 3**: The review status updates from `queued_for_review` to `verified`, promoting the label from `uncertain` to its true physical class.
