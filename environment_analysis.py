"""
TRACKSCAN V2 — Environmental Analysis Engine
Evaluates visual environmental robustness (lighting, shadows, moisture, haze)
and models physical track environmental parameters.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("EnvironmentAnalysis")


@dataclass
class EnvironmentalTelemetry:
    rail_temperature_c: Optional[float] = None       # Measured via infrared pyrometer
    ambient_temperature_c: Optional[float] = None    # Ambient air temperature
    humidity_pct: Optional[float] = None             # Relative humidity
    weather_condition: str = "unknown"               # clear, overcast, rain, snow, fog
    track_type: str = "jointed_track"                # jointed_track, continuous_welded_rail (CWR)
    nominal_rail_length_m: float = 25.0              # Typical jointed track panel length (m)
    neutral_temperature_c: float = 30.0             # Stress-free rail neutral temperature (°C)
    alpha_expansion_per_c: float = 1.15e-5           # Steel thermal expansion coefficient (1/°C)


@dataclass
class VisualEnvironmentAssessment:
    mean_luminance: float
    contrast_std: float
    shadow_area_ratio: float
    sharpness_laplacian: float
    specular_reflection_ratio: float
    environmental_condition_tag: str
    visual_confidence_factor: float
    risk_warnings: list[str]


def assess_visual_environment(image_path: Path | str) -> VisualEnvironmentAssessment:
    """
    Extracts lighting, shadow density, specular glare, and sharpness metrics
    directly from the rail photograph to assess visual detection robustness.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        raise ValueError(f"Unable to read image at: {image_path}")

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # 1. Luminance & Contrast
    mean_lum = float(np.mean(gray))
    contrast_std = float(np.std(gray))

    # 2. Shadow Area Ratio (dark regions below 30% of image mean)
    shadow_mask = gray < (mean_lum * 0.45)
    shadow_ratio = float(np.count_nonzero(shadow_mask)) / float(h * w)

    # 3. Specular Reflection (overexposed white hot spots from wet metal / sun glare)
    specular_mask = gray > 245
    specular_ratio = float(np.count_nonzero(specular_mask)) / float(h * w)

    # 4. Sharpness
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Environmental Classification
    warnings = []
    confidence_factor = 1.0

    if mean_lum < 50:
        tag = "LOW_LIGHT_POOR_VISIBILITY"
        warnings.append("Insufficient illumination; edge definition degraded.")
        confidence_factor *= 0.65
    elif shadow_ratio > 0.25 and contrast_std > 60:
        tag = "HARSH_SUN_STRONG_SHADOWS"
        warnings.append("High-contrast cast shadows present; elevated false-positive crack risk.")
        confidence_factor *= 0.80
    elif specular_ratio > 0.05:
        tag = "WET_SURFACE_OR_SUN_GLARE"
        warnings.append("Specular reflections on rail surface; potential gap occlusion.")
        confidence_factor *= 0.75
    elif sharpness < 100:
        tag = "MOTION_BLUR_OR_DEFOCUS"
        warnings.append("Image sharpness below inspection threshold; micro-cracks may be missed.")
        confidence_factor *= 0.70
    else:
        tag = "NOMINAL_INSPECTION_CONDITIONS"

    return VisualEnvironmentAssessment(
        mean_luminance=round(mean_lum, 2),
        contrast_std=round(contrast_std, 2),
        shadow_area_ratio=round(shadow_ratio, 4),
        sharpness_laplacian=round(sharpness, 2),
        specular_reflection_ratio=round(specular_ratio, 4),
        environmental_condition_tag=tag,
        visual_confidence_factor=round(confidence_factor, 2),
        risk_warnings=warnings,
    )


def compute_theoretical_rail_movement(telemetry: EnvironmentalTelemetry) -> Dict[str, Any]:
    """
    Computes idealized unconstrained thermal rail expansion:
    ΔL = α × L × (T_rail - T_neutral)
    """
    if telemetry.rail_temperature_c is None:
        return {
            "status": "UNAVAILABLE",
            "message": "Physical thermal assessment unavailable: rail temperature not provided.",
            "delta_l_mm": None,
            "expected_thermal_gap_mm": None,
        }

    t_rail = telemetry.rail_temperature_c
    t_neutral = telemetry.neutral_temperature_c
    l_rail = telemetry.nominal_rail_length_m
    alpha = telemetry.alpha_expansion_per_c

    delta_t = t_rail - t_neutral
    delta_l_m = alpha * l_rail * delta_t
    delta_l_mm = delta_l_m * 1000.0  # Convert to mm

    # Nominal design joint gap at neutral temp is typically 6.0 mm
    nominal_joint_gap_mm = 6.0
    expected_gap_mm = max(0.0, nominal_joint_gap_mm - delta_l_mm)

    return {
        "status": "CALCULATED_THEORETICAL",
        "rail_temp_c": t_rail,
        "neutral_temp_c": t_neutral,
        "delta_t_c": round(delta_t, 2),
        "delta_l_mm": round(delta_l_mm, 2),
        "expected_thermal_gap_mm": round(expected_gap_mm, 2),
        "safe_gap_range_mm": (max(0.0, round(expected_gap_mm - 4.0, 2)), round(expected_gap_mm + 5.0, 2)),
        "disclaimer": "Physical reference model for unconstrained expansion. Subject to track anchorage and local railway engineering codes.",
    }


if __name__ == "__main__":
    ROOT_DIR = Path(__file__).resolve().parent
    test_img = ROOT_DIR / "dataset" / "test" / "images" / "Image-072_jpg.rf.97b2a56484d158096aa94981fb275b5c.jpg"
    logger.info("Testing Visual Environment Assessment...")
    env_eval = assess_visual_environment(test_img)
    logger.info(f"Visual Assessment: {asdict(env_eval)}")

    logger.info("Testing Thermal Movement Computation (Hot Summer: 52°C)...")
    hot_telemetry = EnvironmentalTelemetry(rail_temperature_c=52.0)
    logger.info(f"Summer Result: {compute_theoretical_rail_movement(hot_telemetry)}")

    logger.info("Testing Thermal Movement Computation (Cold Winter: -8°C)...")
    cold_telemetry = EnvironmentalTelemetry(rail_temperature_c=-8.0)
    logger.info(f"Winter Result: {compute_theoretical_rail_movement(cold_telemetry)}")
