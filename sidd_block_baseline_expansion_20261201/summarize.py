"""Validate benchmark outputs and prepare paper figures and numerical tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
SCENES = {"strong": (2, 3, 6, 7), "convex": (4, 5, 8, 10)}
BUDGETS = (5, 10, 20)
THRESHOLDS = (1e-4, 1e-6, 1e-8)
CAP = 160
EXTENDED_CAP = 2000
STRONG_EXTENDED_METHODS = ("ISTA", "M-APM", "B-adaPG")
METHODS = {
    "strong": ("sr2", "split", "learned", "FISTA-SC", "ISTA", "M-APM", "AdProxBB", "ABF-SC", "B-adaPG"),
    "convex": ("sr2", "split", "learned", "PDHG", "FISTA", "M-APM", "AC-FGM", "GPGM", "B-adaPG"),
}
LABELS = {"sr2": "SR2", "split": "Split", "learned": "Learned split"}
REGIMES = {"strong": ("Strongly convex", "强凸"), "convex": ("General convex", "一般凸")}
QUALITY = ("psnr_db", "missing_psnr_db", "ssim", "ms_ssim", "gmsd")
COLORS = ("#434343", "#0B6295", "#C83234", "#13785D", "#6F4490", "#A65119", "#527889", "#674D37", "#977418")
DASHES = ("-.", "--", "-", "-", "--", "-.", ":", (0, (5, 2, 1, 2, 1, 2)), (0, (1, 1, 4, 1)))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelcolor": "#212529",
    "xtick.color": "#343A40",
    "ytick.color": "#343A40",
    "pdf.fonttype": 42,
    "savefig.facecolor": "white",
})


def label(method):
    return LABELS.get(method, method)


def folder(regime, scene):
    return RUNS / regime / f"S{scene:02d}"


def method_folder(regime, scene, method):
    if method == "PDHG":
        primal_dual = HERE / "pdhg_runs" / regime / f"S{scene:02d}" / method
        if (primal_dual / "done.json").exists():
            return primal_dual
    return folder(regime, scene) / method


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as source:
        return list(csv.DictReader(source))


def write_csv(name, rows):
    keys = dict.fromkeys(key for row in rows for key in row)
    with (HERE / name).open("w", newline="", encoding="utf-8-sig") as dest:
        writer = csv.DictWriter(dest, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_results():
    curves, all_quality, all_hits, timing = {}, [], [], []
    source_hashes = set()
    for regime, methods in METHODS.items():
        for scene in SCENES[regime]:
            root = folder(regime, scene)
            meta = json.loads((root / "instance.json").read_text(encoding="utf-8"))
            assert meta["shape"] == [1792, 1792] and meta["cap"] == CAP
            assert tuple(meta["budgets"]) == BUDGETS
            assert .399 < meta["observed_fraction"] < .401 and meta["reference_uncertainty"] < 1e-11
            assert meta["mu"] == (.01 if regime == "strong" else 0)
            assert meta["source_sha256"] not in source_hashes
            source_hashes.add(meta["source_sha256"])
            for method in methods:
                where = method_folder(regime, scene, method)
                trace_folder, cap = where, CAP
                extension = None
                if regime == "strong" and method in STRONG_EXTENDED_METHODS:
                    extension = "runs_strong_extended"
                elif regime == "convex" and method != "learned":
                    extension = {
                        "sr2": "runs_convex_sr2_extended",
                        "split": "runs_convex_split_extended",
                    }.get(method, "runs_convex_extended")
                if extension:
                    trace_folder = HERE / extension / regime / root.name / method
                    extended_meta = json.loads((trace_folder.parent / "instance.json").read_text(encoding="utf-8"))
                    assert extended_meta == {**meta, "cap": EXTENDED_CAP}
                    cap = EXTENDED_CAP
                done = json.loads((trace_folder / "done.json").read_text(encoding="utf-8"))
                assert done["method"] == method
                rows = read_csv(trace_folder / "curve.csv")
                gap = np.array([float(row["gap_upper"]) for row in rows])
                times = np.array([float(row["seconds"]) for row in rows])
                if cap == EXTENDED_CAP:
                    original = read_csv(where / "curve.csv")
                    assert len(original) == CAP + 1 and len(rows) > len(original)
                    np.testing.assert_allclose(
                        gap[:len(original)], [float(row["gap_upper"]) for row in original],
                        rtol=1e-10, atol=1e-13, err_msg=f"{root.name} {method}",
                    )
                assert np.allclose(gap[0], 1, rtol=0, atol=1e-10)
                assert np.isfinite(gap).all() and np.all(gap >= 0)
                assert np.isfinite(times).all() and np.all(np.diff(times) >= 0)
                assert [int(row["k"]) for row in rows] == list(range(len(rows)))
                assert max(BUDGETS) <= len(rows) - 1 <= cap
                assert len(rows) - 1 == cap or gap[-1] <= 1e-9
                curves[regime, scene, method] = gap, times

                persistent = np.maximum.accumulate(gap[::-1])[::-1]
                for threshold in THRESHOLDS:
                    positions = np.flatnonzero(persistent <= threshold)
                    k = int(positions[0]) if positions.size else None
                    all_hits.append(dict(regime=regime, scene=f"S{scene:02d}", method=label(method),
                                         threshold=threshold, reached=k is not None, iteration=k,
                                         seconds=times[k] if k is not None else None,
                                         observed_steps=len(gap)-1, terminal_gap=gap[-1]))

                for row in read_csv(where / "quality.csv"):
                    k = int(row.pop("k"))
                    if k not in BUDGETS:
                        continue
                    with Image.open(where / f"frame_{k:03d}.png") as image:
                        assert image.size == (1792, 1792)
                        image.verify()
                    quality = {key: float(value) for key, value in row.items() if value}
                    assert all(np.isfinite(quality[key]) for key in QUALITY)
                    all_quality.append(dict(regime=regime, scene=f"S{scene:02d}", method=label(method),
                                            iteration=k, gap=gap[k], seconds=times[k], **quality))
                timing.append(dict(regime=regime, scene=f"S{scene:02d}", method=label(method),
                                   **{key: value for key, value in done.items() if key != "method"},
                                   terminal_iteration=len(gap)-1, terminal_seconds=times[-1]))
    assert len(curves) == 72 and len(all_quality) == 216 and len(all_hits) == 216
    return curves, all_quality, all_hits, timing


def aggregate(all_quality, all_hits):
    quality, hits = [], []
    for regime, methods in METHODS.items():
        for method in methods:
            name = label(method)
            for k in BUDGETS:
                rows = [r for r in all_quality if (r["regime"], r["method"], r["iteration"]) == (regime, name, k)]
                assert len(rows) == len(SCENES[regime])
                quality.append(dict(regime=regime, method=name, iteration=k,
                                    median_gap=float(median(row["gap"] for row in rows)),
                                    median_seconds=median(row["seconds"] for row in rows),
                                    **{f"mean_{key}": mean(row[key] for row in rows) for key in QUALITY}))
            for tol in THRESHOLDS:
                rows = [r for r in all_hits if (r["regime"], r["method"], r["threshold"]) == (regime, name, tol)]
                reached = [r for r in rows if r["reached"]]
                complete = len(reached) == len(SCENES[regime])
                hits.append(dict(regime=regime, method=name, threshold=tol, reached=len(reached),
                                 median_iteration=median(r["iteration"] for r in reached) if complete else None,
                                 median_seconds=median(r["seconds"] for r in reached) if complete else None))
    return quality, hits


def draw_curves(curves, regime):
    methods = METHODS[regime]
    scenes = SCENES[regime]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    fig.subplots_adjust(left=.085, right=.978, bottom=.255, top=.86, wspace=.22)
    fig.text(.085, .947, f"{REGIMES[regime][0]} block inpainting", fontsize=15, weight="bold")
    subtitle = "Median across four SIDD scenes"
    if regime == "convex":
        subtitle += "  |  SR2 and FISTA coincide by iteration"
    fig.text(.085, .899, subtitle, fontsize=10, color="#545D66")
    last_iteration = max(len(curves[regime, scene, method][0]) - 1
                         for scene in scenes for method in methods)
    extended = last_iteration > CAP
    plot_limit = 50 * ((last_iteration + 49) // 50) if extended else last_iteration
    grid = np.arange(plot_limit + 1)
    horizon = max(curves[regime, scene, method][1][-1] for scene in scenes for method in methods)
    time_grid = np.r_[0., np.geomspace(min(.005, horizon/1000), horizon, 1600)]
    for i, method in enumerate(methods):
        traces = [curves[regime, scene, method] for scene in scenes]
        samples = []
        for gap, times in traces:
            values = np.pad(gap, (0, len(grid) - len(gap)), mode="edge")
            if gap[-1] > 1e-9:
                values[len(gap):] = np.nan
            samples.append(values)
        style = dict(color=COLORS[i], linestyle=DASHES[i], linewidth=2.1 if i in (1, 2) else 1.35,
                     label=label(method), zorder=5 if i == 2 else 3)
        if regime == "convex" and method == "sr2":
            style.update(linestyle="-", linewidth=1.85)
        if method == "FISTA":
            style.update(color="#B897D1", linestyle=(0, (1.4, 2.8)), zorder=4)
        axes[0].plot(grid, np.maximum(1e-12, np.median(samples, axis=0)), **style)
        time_samples = []
        for gap, times in traces:
            ids = np.searchsorted(times, time_grid, side="right") - 1
            observed = gap[np.maximum(ids, 0)]
            if gap[-1] > 1e-9:
                observed = np.where(time_grid <= times[-1], observed, np.nan)
            time_samples.append(observed)
        axes[1].plot(time_grid, np.maximum(1e-12, np.median(time_samples, axis=0)), **style)
    for ax, xlab in zip(axes, ("Outer iterations", "Solver time (s, logarithmic above 1 s)")):
        ax.set_xlabel(xlab)
        ax.set_yscale("log")
        ax.set_ylim(7e-13, 2)
        ax.set_yticks([1e-12, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1])
        ax.set_xlim(left=0.)
        ax.grid(True, color="#E3E8EC", linewidth=.7, zorder=0)
    axes[0].set_xlim(right=plot_limit)
    if extended:
        axes[0].set_xscale("symlog", linthresh=CAP)
        ticks = [0, 50, 100, CAP]
        ticks.extend(k for k in (300, 500, 750, 1000, 1500) if k <= .8 * plot_limit)
        ticks.append(plot_limit)
        axes[0].set_xticks(ticks, labels=[str(k) for k in ticks])
        axes[0].set_xlabel(f"Outer iterations (logarithmic above {CAP})")
    axes[0].set_ylabel("Normalized objective-gap upper bound")
    axes[1].set_xscale("symlog", linthresh=1.)
    axes[1].set_xlim(right=horizon)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.52, .045), ncol=5, frameon=False)
    fig.savefig(HERE / f"{regime}_convergence.pdf")
    plt.close(fig)


def observed_scores(regime, scene):
    source = folder("convex", scene)
    if regime == "strong":
        for file in ("reference.png", "input.png"):
            assert hashlib.sha256((source / file).read_bytes()).digest() == hashlib.sha256(
                (folder(regime, scene) / file).read_bytes()).digest()
    row = read_csv(source / "sr2" / "quality.csv")[0]
    assert int(row["k"]) == 0
    return row


def score_text(scores):
    return f'{float(scores["psnr_db"]):.2f} dB / {float(scores["ssim"]):.4f}'


def draw_montage(regime, budget, all_quality, output=HERE):
    methods = ("learned", "split", "sr2", *METHODS[regime][3:])
    scenes = SCENES[regime]
    tile = 1.49
    col_pitch, row_pitch = tile + .055, tile + .215
    width = .59 + (len(methods) + 1) * col_pitch + tile + .17
    height = .36 + len(scenes) * row_pitch + .19
    fig = plt.figure(figsize=(width, height))
    for row, scene in enumerate(scenes):
        root = folder(regime, scene)
        name = f"S{scene:02d}"
        scores = {r["method"]: r for r in all_quality if (r["regime"], r["scene"], r["iteration"]) ==
                  (regime, name, budget)}
        assert set(scores) == set(map(label, methods))
        panels = [
            ("Original", root / "reference.png", ""),
            ("Observed", root / "input.png", score_text(observed_scores(regime, scene))),
            *(("Learned splitting" if method == "learned" else label(method),
               method_folder(regime, scene, method) / f"frame_{budget:03d}.png",
               score_text(scores[label(method)])) for method in methods),
        ]
        y = height - .36 - row * row_pitch - tile
        fig.text(.39 / width, (y + tile / 2) / height, name, ha="right", va="center", fontsize=10)
        for col, (title, path, score) in enumerate(panels):
            x = .59 + col * col_pitch
            ax = fig.add_axes((x / width, y / height, tile / width, tile / height))
            with Image.open(path) as source:
                assert source.mode.startswith("I;16") or source.mode == "I"
                image = source.convert("F").resize((520, 520), Image.Resampling.LANCZOS)
                panel = np.rint(np.clip(np.asarray(image) / 257, 0, 255)).astype(np.uint8)
            ax.imshow(panel, cmap="gray", vmin=0, vmax=255, interpolation="none")
            ax.set_axis_off()
            center = (x + tile / 2) / width
            if row == 0:
                fig.text(center, (y + tile + .075) / height, title, ha="center", va="bottom", fontsize=12)
            fig.text(center, (y - .044) / height, score, ha="center", va="top", fontsize=11)
    fig.text(.59 / width, .035 / height, f"{REGIMES[regime][0]} block inpainting  |  {budget} outer iterations  |  PSNR / SSIM",
             fontsize=9, color="#40464F", va="bottom")
    fig.savefig(output / f"{regime}_montage_k{budget:02d}.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--convergence-only", action="store_true")
    parser.add_argument("--regime", choices=METHODS)
    args = parser.parse_args()
    curves, all_quality, all_hits, timing = read_results()
    quality, hits = aggregate(all_quality, all_hits)
    trajectories = [
        dict(regime=regime, scene=f"S{scene:02d}", method=label(method), iteration=k, seconds=t,
             normalized_gap_upper=g)
        for (regime, scene, method), (gap, times) in curves.items()
        for k, (g, t) in enumerate(zip(gap, times))
    ]
    for file, data in (("quality_per_scene.csv", all_quality), ("thresholds_per_scene.csv", all_hits),
                       ("quality_summary.csv", quality), ("thresholds_summary.csv", hits),
                       ("solver_costs.csv", timing), ("solver_trajectories.csv", trajectories)):
        write_csv(file, data)
    for regime in (args.regime,) if args.regime else METHODS:
        draw_curves(curves, regime)
        if args.convergence_only:
            continue
        for budget in (10, 20):
            draw_montage(regime, budget, all_quality)


if __name__ == "__main__":
    main()
