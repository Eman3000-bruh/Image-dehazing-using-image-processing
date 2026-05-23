#!/usr/bin/env python3
"""
Command-line interface for the haze enhancement pipeline.

Usage examples
--------------
# Run with defaults, save final output:
python enhance.py input.jpg --output result.jpg

# Tune CLAHE and gamma:
python enhance.py input.jpg --clip-limit 3.0 --gamma 1.4 --output result.jpg

# Skip saturation boost, equalise G+B channels before contrast stretching:
python enhance.py input.jpg --no-saturation --equalize GB --output result.jpg

# Show every pipeline stage in a window:
python enhance.py input.jpg --show-stages

# Save every intermediate stage as separate files:
python enhance.py input.jpg --save-stages --output result.jpg
"""

import argparse
import sys
from pathlib import Path

import cv2

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).parent / "src"))

from enhance import PipelineConfig, run_pipeline, save_result, show_pipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enhance hazy or underwater images using a classical CV pipeline.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument("input", help="Path to the input image.")
    parser.add_argument(
        "--output", "-o", default=None,
        help="Save the final enhanced image to this path. "
             "If omitted, no file is saved.",
    )

    # --- Dehazing ---
    dehaze_g = parser.add_argument_group("Dehazing (Stage 1)")
    dehaze_g.add_argument(
        "--clip-limit", type=float, default=2.0,
        help="CLAHE contrast clip limit.",
    )
    dehaze_g.add_argument(
        "--tile-grid-size", type=int, default=8,
        help="CLAHE tile grid size (pixels).",
    )
    dehaze_g.add_argument(
        "--no-saturation", action="store_true",
        help="Disable saturation boost.",
    )
    dehaze_g.add_argument(
        "--saturation-scale", type=float, default=1.5,
        help="Saturation multiplier (used when saturation boost is enabled).",
    )
    dehaze_g.add_argument(
        "--gamma", type=float, default=1.2,
        help="Gamma correction exponent (>1 darkens).",
    )

    # --- Contrast ---
    contrast_g = parser.add_argument_group("Contrast Stretching (Stage 2)")
    contrast_g.add_argument(
        "--equalize", type=str, default="",
        metavar="CHANNELS",
        help="Channels to histogram-equalise before stretching, e.g. 'GB' or 'RGB'.",
    )

    # --- Bilateral ---
    bilateral_g = parser.add_argument_group("Bilateral Filter (Stage 3)")
    bilateral_g.add_argument(
        "--bilateral-diameter", type=int, default=5,
        help="Neighbourhood diameter for bilateral filter.",
    )
    bilateral_g.add_argument(
        "--sigma-color", type=float, default=75.0,
        help="Bilateral filter colour sigma.",
    )
    bilateral_g.add_argument(
        "--sigma-space", type=float, default=75.0,
        help="Bilateral filter spatial sigma.",
    )

    # --- Display ---
    display_g = parser.add_argument_group("Display")
    display_g.add_argument(
        "--show-stages", action="store_true",
        help="Show all pipeline stages in a matplotlib window.",
    )
    display_g.add_argument(
        "--save-stages", action="store_true",
        help="Save each intermediate stage as a separate file alongside --output.",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # --- Load image ---
    image = cv2.imread(args.input)
    if image is None:
        sys.exit(f"Error: could not read image at '{args.input}'")

    print(f"Input : {args.input}  ({image.shape[1]}×{image.shape[0]})")

    # --- Build config ---
    config = PipelineConfig(
        clip_limit=args.clip_limit,
        tile_grid_size=args.tile_grid_size,
        boost_saturation=not args.no_saturation,
        saturation_scale=args.saturation_scale,
        gamma=args.gamma,
        equalize_channels=args.equalize.upper(),
        bilateral_diameter=args.bilateral_diameter,
        bilateral_sigma_color=args.sigma_color,
        bilateral_sigma_space=args.sigma_space,
    )

    # --- Run pipeline ---
    stages = run_pipeline(image, config)
    print("Pipeline complete.")

    # --- Save final output ---
    if args.output:
        save_result(stages["final"], args.output)

    # --- Save intermediate stages ---
    if args.save_stages and args.output:
        stem = Path(args.output).stem
        suffix = Path(args.output).suffix
        parent = Path(args.output).parent
        for stage_name, stage_img in stages.items():
            if stage_name == "final":
                continue
            out_path = str(parent / f"{stem}_{stage_name}{suffix}")
            save_result(stage_img, out_path)

    # --- Display ---
    if args.show_stages:
        import matplotlib.pyplot as plt
        show_pipeline(stages)
        plt.show()
    elif not args.output:
        # No output path and no display flag — show the before/after at minimum
        import matplotlib.pyplot as plt
        from enhance.utils import show_comparison
        show_comparison(stages["original"], stages["final"])
        plt.show()


if __name__ == "__main__":
    main()
