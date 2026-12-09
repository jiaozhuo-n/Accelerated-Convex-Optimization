"""Draw four standalone convergence figures from the saved SIDD benchmark."""
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np

if __package__:
    from .summarize import CAP, HERE, METHODS, SCENES, label, read_csv
else:
    from summarize import CAP, HERE, METHODS, SCENES, label, read_csv


DEST = HERE.parent / "figures"
STYLES = {
    "split": ("o", "--"),
    "learned": ("D", "-"),
    "sr2": ("s", "-"),
    "FISTA-SC": ("^", "--"),
    "ISTA": ("v", "--"),
    "PDHG": ("v", "--"),
    "FISTA": ("^", "-"),
    "M-APM": ("<", "-."),
    "AdProxBB": ("p", ":"),
    "AC-FGM": ("p", ":"),
    "ABF-SC": ("P", "-."),
    "GPGM": ("P", "-."),
    "B-adaPG": ("X", ":"),
}
NAMES = {"split": "Splitting", "learned": "Learned splitting"}
ORDER = ("learned", "split", "sr2")


def load_traces(path=HERE / "solver_trajectories.csv"):
    traces = {}
    for row in read_csv(path):
        key = (row["regime"], row["scene"], row["method"])
        traces.setdefault(key, []).append((int(row["iteration"]), float(row["seconds"]),
                                           float(row["normalized_gap_upper"])))
    return {key: np.array(values).T for key, values in traces.items()}


def plot(regime, horizontal, traces):
    is_time = horizontal == "time"
    methods = (*ORDER, *(method for method in METHODS[regime] if method not in ORDER))
    series = {method: [traces[regime, f"S{scene:02d}", label(method)] for scene in SCENES[regime]]
              for method in methods}
    column = int(is_time)
    limit = max(trace[column, -1] for group in series.values() for trace in group)
    fig, ax = plt.subplots(figsize=(6.7, 5.0))
    fig.subplots_adjust(left=.135, right=.973, bottom=.137, top=.957)
    linear = 1 if is_time else CAP
    ax.set_xscale("symlog", linthresh=linear)
    ax.set_yscale("log")

    if is_time:
        step = 50 if limit <= 200 else 100
        limit = step * np.ceil(limit / step)
        x_ticks = [x for x in (0, .3, 1, 3, 10, 30, 100, 300, 500) if x <= .9 * limit]
        ax.set_xlabel("Solver time")
        grid = np.unique(np.concatenate(([0, limit], *(trace[1] for group in series.values() for trace in group))))
    else:
        limit = 50 * np.ceil(limit / 50)
        x_ticks = [0, 50, 100, CAP, 300, 500]
        if limit >= 950:
            x_ticks.append(750)
        ax.set_xlabel(r"Outer iterations $k$")
        grid = np.arange(int(limit) + 1)

    ax.set_xlim(0, limit)
    ax.set_xticks([*x_ticks, limit], labels=[f"{x:g}" for x in (*x_ticks, limit)])
    transform = ax.xaxis.get_transform()
    display_grid = transform.transform(grid)
    fractions = np.linspace(.035, .968, 19)
    anchor = np.unique(np.searchsorted(display_grid, display_grid[-1] * fractions))

    for i, method in enumerate(methods):
        samples = []
        for trace in series[method]:
            x, gap = trace[column], trace[2]
            ids = np.searchsorted(x, grid, side="right") - 1
            values = gap[np.maximum(ids, 0)]
            if gap[-1] > 1e-9:
                values[grid > x[-1]] = np.nan
            samples.append(values)
        values = np.median(samples, axis=0)
        finite = np.isfinite(values)
        assert np.any(finite) and np.all(values[finite] > 0), (regime, method)
        last = np.flatnonzero(finite)[-1]
        changes = np.flatnonzero(values[:last] != values[1:last + 1])
        settling = changes[-1] + 1 if changes.size else last
        marker_positions = anchor[anchor <= settling]
        if regime == "convex" and not is_time and method in ("sr2", "FISTA"):
            # Their iteration traces coincide. Alternate marker locations along the shared line.
            marker_positions = marker_positions[::2] if method == "sr2" else marker_positions[1::2]
        elif i % 2:
            marker_positions = marker_positions[1:][::2]
        else:
            marker_positions = marker_positions[::2]

        marker, linestyle = STYLES[method]
        own = method in ("split", "learned")
        ax.plot(grid, values, label=NAMES.get(method, label(method)),
                color="#0000ff" if own else "#000000", marker=marker,
                markerfacecolor="none", markersize=4.5, markeredgewidth=.85,
                markevery=marker_positions.tolist(), linestyle=linestyle,
                linewidth=1.25 if own else .95, zorder=4 if own else 3,
                drawstyle="steps-post" if is_time else "default", clip_on=True)

    ax.set_ylim(1e-10, 2)
    ax.set_ylabel(r"Normalized objective-gap upper bound $G_k$")
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=14))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(which="major", color="#d8d8d8", linewidth=.55)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    ax.tick_params(which="minor", length=2)
    ax.legend(loc="lower left" if is_time else "upper right", ncols=1, fontsize=10,
              fancybox=False, framealpha=1,
              edgecolor="#252525", borderpad=.38, labelspacing=.23, handlelength=2.5,
              handletextpad=.47).get_frame().set_linewidth(.65)
    if regime == "convex" and not is_time:
        ax.text(.023, .026, "SR2 and FISTA coincide by iteration", transform=ax.transAxes,
                fontsize=8.7)

    path = DEST / f"{regime}_convergence_{horizontal}.pdf"
    fig.savefig(path)
    plt.close(fig)
    print(path)


def use_curve_style():
    plt.rcParams.update({"font.family": ["Times New Roman", "DejaVu Serif"], "mathtext.fontset": "stix",
                         "axes.labelsize": 12, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
                         "axes.spines.top": True, "axes.spines.right": True, "axes.linewidth": .65,
                         "axes.labelcolor": "black", "xtick.color": "black", "ytick.color": "black",
                         "pdf.fonttype": 42})


def main():
    use_curve_style()
    traces = load_traces()
    DEST.mkdir(exist_ok=True)
    for regime in METHODS:
        for horizontal in ("iterations", "time"):
            plot(regime, horizontal, traces)


if __name__ == "__main__":
    main()
