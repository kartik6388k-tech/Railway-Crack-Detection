"""
TRACKSCAN V2 — Environmental Analysis Engine
Evaluates visual environmental robustness (lighting, shadows, moisture, haze)
and models physical track environmental parameters.
"""

from __future__ import annotations

import argparse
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


def create_parser() -> argparse.ArgumentParser:
    """Create command-line argument parser with rich guiding descriptions."""
    parser = argparse.ArgumentParser(
        description="TRACKSCAN V2.1 -- Environmental Analysis & Thermal Physics Engine",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Thermal Modeling Formula:
  dL = alpha * L * (T_rail - T_neutral)
  where alpha = 1.15e-5 / C (structural rail steel)

Usage Examples:
  # 1. Assess visual lighting, shadows, and glints in a track image:
  python environment_analysis.py --image "dataset/test/images/Image-072_jpg.rf.97b2a56484d158096aa94981fb275b5c.jpg"

  # 2. Calculate physical thermal movement for rail temperature of 48 C:
  python environment_analysis.py --temperature 48.0

  # 3. Custom panel length (e.g. 50m) and neutral stress-free temperature (32 C):
  python environment_analysis.py --temperature 55.0 --rail-length 50.0 --neutral-temp 32.0

  # 4. Run built-in demo scenarios:
  python environment_analysis.py --demo
        """,
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run built-in test scenarios (hot summer 52 C, cold winter -8 C, and sample image assessment).",
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=None,
        help="Path to track image to evaluate luminance, contrast, shadows, and specular reflections.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Current rail surface temperature in deg C (from infrared pyrometer).",
    )
    parser.add_argument(
        "--ambient-temp",
        type=float,
        default=None,
        help="Ambient air temperature in deg C.",
    )
    parser.add_argument(
        "--rail-length",
        type=float,
        default=25.0,
        help="Nominal jointed track panel length in meters (default: 25.0 m).",
    )
    parser.add_argument(
        "--neutral-temp",
        type=float,
        default=30.0,
        help="Stress-free rail neutral temperature in deg C (default: 30.0 C).",
    )
    return parser


if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()

    ROOT_DIR = Path(__file__).resolve().parent

    if args.image is not None:
        if not args.image.exists():
            logger.error(f"Image not found: {args.image}")
            raise SystemExit(1)
        env_eval = assess_visual_environment(args.image)
        print("\n" + "=" * 60)
        print("TRACKSCAN V2.1 -- Visual Environment Assessment Result")
        print("=" * 60)
        for key, value in asdict(env_eval).items():
            print(f"  {key:<30}: {value}")
        print("=" * 60 + "\n")

    if args.temperature is not None:
        telemetry = EnvironmentalTelemetry(
            rail_temperature_c=args.temperature,
            ambient_temperature_c=args.ambient_temp,
            nominal_rail_length_m=args.rail_length,
            neutral_temperature_c=args.neutral_temp,
        )
        result = compute_theoretical_rail_movement(telemetry)
        print("\n" + "=" * 60)
        print(f"TRACKSCAN V2.1 -- Thermal Movement Calculation ({args.temperature} C)")
        print("=" * 60)
        for key, value in result.items():
            print(f"  {key:<25}: {value}")
        print("=" * 60 + "\n")

    if args.demo or (args.image is None and args.temperature is None):
        test_img = ROOT_DIR / "dataset" / "test" / "images" / "Image-072_jpg.rf.97b2a56484d158096aa94981fb275b5c.jpg"
        print("\n" + "=" * 60)
        print("TRACKSCAN V2.1 -- Running Environment Demo Scenarios")
        print("=" * 60)
        if test_img.exists():
            logger.info("Evaluating Sample Image Visual Environment...")
            env_eval = assess_visual_environment(test_img)
            print(f"Visual Assessment Tag : {env_eval.environmental_condition_tag}")
            print(f"Shadow Area Ratio     : {env_eval.shadow_area_ratio*100:.1f}%")
            print(f"Sharpness (Laplacian) : {env_eval.sharpness_laplacian:.1f}")

        logger.info("Evaluating Summer Thermal Expansion (52 C)...")
        hot_res = compute_theoretical_rail_movement(EnvironmentalTelemetry(rail_temperature_c=52.0))
        print(f"Summer Expansion (52 C): {hot_res['expansion_mm']} mm | Safe Range: {hot_res['safe_gap_range_mm']} mm")

        logger.info("Evaluating Winter Thermal Contraction (-8 C)...")
        cold_res = compute_theoretical_rail_movement(EnvironmentalTelemetry(rail_temperature_c=-8.0))
        print(f"Winter Contraction (-8 C): {cold_res['expansion_mm']} mm | Safe Range: {cold_res['safe_gap_range_mm']} mm")
        print("=" * 60 + "\n")
