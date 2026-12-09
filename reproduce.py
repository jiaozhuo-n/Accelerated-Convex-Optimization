"""Run the manuscript's SIDD benchmark with the original iteration budgets."""
import argparse
from pathlib import Path
import subprocess
import sys

from sidd_block_baseline_expansion_20261201.summarize import (
    CAP, EXTENDED_CAP, HERE, METHODS, SCENES, STRONG_EXTENDED_METHODS,
)


def run_scene(regime, scene, root, methods, cap, smoke=False):
    subprocess.run(
        [sys.executable, "-u", str(HERE / "run.py"), regime, str(scene),
         "--root", str(root), "--cap", str(cap), *(["--smoke"] if smoke else []),
         "--only", *methods],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--regime", choices=SCENES)
    parser.add_argument("--scene", type=int, help="run one SIDD scene")
    parser.add_argument("--smoke", action="store_true", help="run two steps of each solver")
    args = parser.parse_args()
    regimes = (args.regime,) if args.regime else tuple(SCENES)
    if args.scene is not None and not any(args.scene in SCENES[regime] for regime in regimes):
        parser.error("scene is outside the selected regime")
    for regime in regimes:
        for scene in SCENES[regime]:
            if args.scene is not None and args.scene != scene:
                continue
            if args.smoke:
                run_scene(regime, scene, Path(__file__).resolve().parent / "smoke",
                          METHODS[regime], CAP, smoke=True)
                continue
            run_scene(regime, scene, HERE / "runs", METHODS[regime], CAP)
            if regime == "strong":
                extensions = {"runs_strong_extended": STRONG_EXTENDED_METHODS}
            else:
                extensions = {
                    "runs_convex_sr2_extended": ("sr2",),
                    "runs_convex_split_extended": ("split",),
                    "runs_convex_extended": METHODS[regime][3:],
                }
            for name, methods in extensions.items():
                run_scene(regime, scene, HERE / name, methods, EXTENDED_CAP)


if __name__ == "__main__":
    main()
