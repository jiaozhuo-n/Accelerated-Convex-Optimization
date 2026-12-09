"""Retrain either residual network in a separate output directory."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("regime", choices=("strong", "convex"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    destination = root / "trained_models" / args.regime
    destination.mkdir(parents=True, exist_ok=True)
    if args.regime == "strong":
        from sidd_pixel_inpainting_20261129 import run as strong

        strong.HERE = destination
        strong.CHECKPOINT = destination / "inpainting_residual.pt"
        strong.fit()
    else:
        from sidd_general_convex_block_20261201 import pilot

        core = pilot.gc
        core.HERE = destination
        core.CHECKPOINT = destination / "block_residual.pt"
        core.PENALTY = pilot.PENALTY
        core.examples = pilot.examples
        core.fit(120)


if __name__ == "__main__":
    main()
