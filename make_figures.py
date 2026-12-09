"""Regenerate the experimental curves, PSNR charts, and reconstruction panels."""
import argparse
from pathlib import Path
import subprocess
import sys

from sidd_block_baseline_expansion_20261201 import summarize
from sidd_block_baseline_expansion_20261201.plot_separate_convergence import (
    load_traces, plot, use_curve_style,
)
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "figures"
BUDGETS = {"strong": 10, "convex": 20}
HATCH = {
    "SR2": "/", "Split": "x", "Learned split": None, "FISTA-SC": ".", "FISTA": ".",
    "ISTA": "\\", "PDHG": "\\", "M-APM": "-", "AdProxBB": "+", "AC-FGM": "+",
    "ABF-SC": "o", "GPGM": "o", "B-adaPG": "|",
}


def draw_psnr(regime, budget, rows):
    selected = [row for row in rows
                if row["regime"] == regime and int(row["iteration"]) == budget]
    methods = [row["method"] for row in selected]
    scores = [float(row["mean_psnr_db"]) for row in selected]
    colors = {"Split": "#c0d7ed", "Learned split": "#528cc8"}
    labels = {"Split": "Splitting", "Learned split": "Learned splitting"}
    with plt.rc_context({"font.family": ["Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "hatch.linewidth": .55,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .8, "axes.labelcolor": "black"}):
        fig, ax = plt.subplots(figsize=(5.55, 5.55))
        fig.subplots_adjust(left=.146, right=.945, bottom=.232, top=.884)
        bars = ax.bar(range(len(methods)), scores, width=.70, edgecolor="black", linewidth=.83,
                      color=[colors.get(method, "#f4f5f6") for method in methods], zorder=3)
        for bar, method in zip(bars, methods):
            bar.set_hatch(HATCH[method])
        values = ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=10.4)
        values[methods.index("Learned split")].set_fontweight("bold")
        ax.set_title(rf"{summarize.REGIMES[regime][0]}, $k={budget}$", loc="left", fontsize=15, pad=11)
        ax.set_ylabel("PSNR (dB)", labelpad=9, fontsize=13)
        ax.set_xticks(range(len(methods)), [labels.get(method, method) for method in methods],
                      rotation=41, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="x", length=0, pad=7, labelsize=11, colors="black")
        ax.tick_params(axis="y", which="major", direction="out", length=3.2,
                       labelsize=11, colors="black")
        ax.tick_params(axis="y", which="minor", direction="out", length=2)
        ax.set_xlim(-.58, len(methods) - .42)
        ax.set_ylim(0, 42)
        ax.yaxis.set_major_locator(MultipleLocator(10))
        ax.yaxis.set_minor_locator(MultipleLocator(5))
        ax.grid(axis="y", color="#d7dce1", linewidth=.65)
        ax.set_axisbelow(True)
        fig.savefig(FIGURES / f"{regime}_psnr_k{budget}.pdf")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fresh", action="store_true", help="summarize completed reruns and include montages")
    args = parser.parse_args()
    FIGURES.mkdir(exist_ok=True)
    data = ROOT / "published_results"
    if args.fresh:
        subprocess.run([sys.executable, str(summarize.HERE / "summarize.py"),
                        "--convergence-only"], check=True)
        data = summarize.HERE
        image_scores = summarize.read_csv(data / "quality_per_scene.csv")
        for row in image_scores:
            row["iteration"] = int(row["iteration"])
        for regime, budget in BUDGETS.items():
            summarize.draw_montage(regime, budget, image_scores, output=FIGURES)
    traces = load_traces(data / "solver_trajectories.csv")
    scores = summarize.read_csv(data / "quality_summary.csv")
    for regime, budget in BUDGETS.items():
        draw_psnr(regime, budget, scores)
    use_curve_style()
    for regime, xaxis in (("strong", "iterations"), ("convex", "iterations"), ("convex", "time")):
        plot(regime, xaxis, traces)


if __name__ == "__main__":
    main()
