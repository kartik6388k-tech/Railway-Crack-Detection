# 02_DATASET_AUDIT.md — In-Depth Dataset Quality & Distribution Audit

**Dataset Name**: Railway Crack Detection (Roboflow Universe v1)  
**Dataset URL**: https://universe.roboflow.com/23f3001829s-workspace/railway-crack-detection-ezd8g-hojvc  
**License**: CC BY 4.0  
**Audit Timestamp**: 2026-10-16T00:25:00Z  

---

## 1. Split Distribution & Annotation Completeness

| Split | Images | Annotated Images | Verified Background (Negatives) | Total Bounding Boxes |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 622 | 446 (71.7%) | 176 (28.3%) | 613 |
| **Valid** | 209 | 195 (93.3%) | 14 (6.7%) | 229 |
| **Test** | 104 | 77 (74.0%) | 27 (26.0%) | 102 |
| **Total** | **935** | **718** | **217 (23.2%)** | **944** |

---

## 2. Image Resolution Heterogeneity

The dataset exhibits wide variance in camera hardware and image resolutions:

| Resolution (WxH) | Image Count | Notes |
| :--- | :---: | :--- |
| 224x224 | 347 |
| 2048x1536 | 184 |
| 4000x3000 | 154 |
| 1536x2048 | 56 |
| 2000x900 | 17 |
| 2040x1536 | 13 |
| 640x368 | 12 |
| 1632x1224 | 11 |

### Observations on Resolution:
- Over 35% of the total dataset consists of small $224 \times 224$ crops.
- The remaining images are high-resolution mobile camera and DSLR captures ($4000 \times 3000$ and $2048 \times 1536$).
- **Implication**: Model training at $640 \times 640$ scales down high-resolution track images while upscaling $224 \times 224$ patches, resulting in uneven bounding-box gradient signals.

---

## 3. Label Quality & Data Leakage Assessment

1. **Class Uniformity**:
   - Exactly 1 class (`0: railway-gap`) is present in the raw dataset.
   - There are **no wheel crack annotations** anywhere in the dataset.
2. **Data Leakage Check**:
   - Consecutive video frame captures (e.g., `Image-403`, `Image-404`, `Image-405`) appear grouped inside the `train` split, avoiding split leakage.
   - Validation split contains distinct track photos with minimal visual overlap.
3. **Background Negative Integrity**:
   - 217 negative images (23.2%) provide strong protection against background false-positive hallucination on clean rails.
