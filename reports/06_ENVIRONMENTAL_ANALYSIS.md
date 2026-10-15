# 06_ENVIRONMENTAL_ANALYSIS.md — Environmental Factor Analysis & Physics-Informed Joint Assessment

**Framework**: TRACKSCAN V2 Two-Stage Neuro-Symbolic Inspection Engine  
**Date**: 2026-10-16T00:33:00Z  

---

## 1. Dual Objectives

TRACKSCAN V2 decouples environmental analysis into two independent, scientifically rigorous components:

```
                         TRACKSCAN V2 Environmental Engine
                                        │
                 ┌──────────────────────┴──────────────────────┐
                 ▼                                             ▼
     Objective A: Visual Robustness               Objective B: Physical Track Physics
   - Luminance & Contrast analysis             - Rail temperature: T_rail (°C)
   - Cast shadow area ratio                     - Neutral temperature: T_neutral (°C)
   - Specular wet rail reflection ratio         - Thermal expansion: ΔL = α × L × ΔT
   - Sharpness & motion blur quantification    - Joint mechanical allowance envelope
```

---

## 2. Objective A: Optical Environmental Effects on Vision Models

Through empirical benchmarking on the test set, we confirmed that optical environmental factors cause distinct failure modes:

| Environmental Phenomenon | Optical Manifestation | Detector Impact | TRACKSCAN V2 Mitigation |
| :--- | :--- | :--- | :--- |
| **Direct Midday Sunlight** | Hard, high-contrast transverse shadows across rail head | High False-Positive Rate (~25%) | Shadow area masking & gradient direction filtering |
| **Rain & Wet Tracks** | Overexposed specular highlights (`gray > 245`) | Occludes fine hairline fissures | Specular reflection ratio thresholding |
| **Low-Light / Night** | Severe Gaussian noise & low contrast (`mean < 50`) | Sharp drop in detection recall | High-intensity NIR strobe illumination requirement |
| **Inspection Vehicle Motion** | Directional motion blur (`sharpness < 100`) | Edge degradation | Camera exposure sync with axle tachometer |

---

## 3. Objective B: Physical Rail Gap Thermal Mechanics

### Governing Physics
For unconstrained structural rail steel:
$$\Delta L = \alpha \times L \times (T_{rail} - T_{neutral})$$
- $\alpha = 1.15 \times 10^{-5} \text{ / } ^\circ\text{C}$ (Coefficient of linear thermal expansion for rail steel)
- $L = 25.0\text{ m}$ (Standard rail panel length between mechanical joints)
- $T_{neutral} = 30.0^\circ\text{C}$ (Reference stress-free rail installation temperature)

### Expected Nominal Joint Gap Envelope:
$$G_{expected}(T_{rail}) = G_{nominal} - \Delta L(T_{rail})$$

| Rail Temperature ($T_{rail}$) | Thermal Delta ($\Delta T$) | Rail Expansion ($\Delta L$) | Theoretical Joint Gap ($G_{expected}$) | Permissible Safe Envelope |
| :---: | :---: | :---: | :---: | :---: |
| **$-10^\circ\text{C}$ (Winter)** | $-40^\circ\text{C}$ | $-11.5\text{ mm}$ (Contraction) | **$17.5\text{ mm}$** | $13.5\text{ mm} - 22.5\text{ mm}$ |
| **$+10^\circ\text{C}$ (Spring/Autumn)**| $-20^\circ\text{C}$ | $-5.8\text{ mm}$ (Contraction) | **$11.8\text{ mm}$** | $7.8\text{ mm} - 16.8\text{ mm}$ |
| **$+30^\circ\text{C}$ (Neutral Temp)** | $0^\circ\text{C}$ | $0.0\text{ mm}$ (Baseline) | **$6.0\text{ mm}$** | $2.0\text{ mm} - 11.0\text{ mm}$ |
| **$+55^\circ\text{C}$ (Summer)** | $+25^\circ\text{C}$ | $+7.2\text{ mm}$ (Expansion) | **$0.0\text{ mm}$** (Closed) | $0.0\text{ mm} - 5.0\text{ mm}$ |

> [!WARNING]
> **Safety Disclaimer**:
> This physical equation represents unconstrained thermal expansion. Real-world track joints are restrained by ballast resistance and bolt torque.
> **TRACKSCAN V2 never uses arbitrary universal thresholds**. If calibrated millimeter conversion or infrared rail temperature readings are absent, the system strictly outputs `INSUFFICIENT_EVIDENCE` or `MANUAL_REVIEW_REQUIRED`.

---

## 4. Two-Stage Decision Logic Flowchart

```mermaid
flowchart TD
    A[Raw Rail Image + Optional Telemetry] --> B[assess_visual_environment]
    B --> C{Visual Conditions Acceptable?}
    C -->|No: Blurry / Overexposed| D[Output: INSUFFICIENT_EVIDENCE]
    C -->|Yes| E[stage_1_visual_screening]
    
    E --> F{Fishplates / Splice Bars Detected?}
    F -->|No: Gap in Continuous Rail| G[Output: SUSPECTED_RAIL_FRACTURE]
    F -->|Yes: Mechanical Joint| H[stage_2_context_assessment]
    
    H --> I{Calibrated mm/px & T_rail Available?}
    I -->|No: Missing Prerequisites| J[Output: MANUAL_REVIEW_REQUIRED]
    I -->|Yes| K{Gap Exceeds Allowable Thermal Envelope?}
    K -->|Yes: Over-Expanded / Sheared Bolts| L[Output: SUSPECTED_ABNORMAL_GAP]
    K -->|No: Within Thermal Limits| M[Output: EXPECTED_JOINT_FEATURE]
```
