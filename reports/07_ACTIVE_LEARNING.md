# 07_ACTIVE_LEARNING.md — Active Learning & Controlled Model Evolution Architecture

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
   $$\text{MDR}_{candidate} \le \text{MDR}_{baseline}$$
   *The candidate model must not miss more true defects than the baseline under any circumstance.*
2. **Mean Average Precision Threshold**:
   $$\text{mAP@50}_{candidate} \ge \text{mAP@50}_{baseline} + 0.01$$
   *The candidate model must demonstrate measurable localization improvement.*

---

## 3. Rollback & Audit Trail Specifications

- **Atomic Checkpoint Rollback**: Baseline model weights are backed up with version tags (`best_v1.0.0.pt`, `best_v2.0.0.pt`).
- **Audit Manifest**: All human review decisions, inspector IDs, and before/after bounding boxes are logged immutably in `active_learning_queue/tasks_manifest.json`.
