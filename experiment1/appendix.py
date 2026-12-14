"""Render appendix and inspection figures from archived experiment results."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
import numpy as np

from .run import read_rows, target_name
from .src.plots import GLOBAL_COLOR, LOCAL_COLOR, LOCAL_DASH, keyed, path_runs

ROOT = Path(__file__).resolve().parent / "results" / "full"
FOLDER = ROOT / "figures"
WEIGHTS = [.50, .60, .70, .80, .90, .99]
ALL_WEIGHTS = [.50, .55, .60, .65, .70, .75, .80, .85, .90, .95, .99]
plt.rcParams.update({"pdf.fonttype": 42, "font.size": 8, "axes.labelsize": 10,
                     "xtick.labelsize": 7, "ytick.labelsize": 7})


def draw(axis, rows, events, issues, members, variable):
    symmetric = float(rows[0]["w"]) == .5
    runs, crossings = path_runs(rows, events, issues, symmetric, members)
    values = []
    for branch, winning, x, points in sorted(runs, key=lambda run: run[1]):
        y = points[:, variable]
        for sign in ([1, -1] if symmetric and variable == 0 and np.max(np.abs(y)) > 1e-8 else [1]):
            line = sign * y
            values.extend(line)
            axis.plot(x, line, color=GLOBAL_COLOR if winning else LOCAL_COLOR,
                      lw=1.8 if winning else .8, linestyle="-" if winning else LOCAL_DASH,
                      solid_capstyle="round", dash_capstyle="butt",
                      zorder=4 if winning else 2,
                      marker="o" if len(x) == 1 else None, markersize=2)
    for alpha, fits in crossings.items():
        axis.axvline(alpha, color="#5f6d7b", lw=.8, ls=(0, (1, 2.6)), zorder=1)
        points = []
        for fit in fits.values():
            value = float(fit["m"] if variable == 0 else fit["s"])
            if symmetric and variable == 0:
                value = abs(value)
                points.extend([value, -value] if value > 1e-8 else [0.])
            else:
                points.append(value)
        points = np.unique(np.round(points, 10))
        values.extend(points)
        axis.scatter([alpha] * len(points), points, s=16, facecolor="white",
                     edgecolor=GLOBAL_COLOR, linewidth=.9, zorder=5)
    for issue in issues:
        axis.axvspan(float(issue["left"]), float(issue["right"]), color="#c99143", alpha=.25)
    axis.set_xlim(0, 1)
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#7d8790")
    axis.tick_params(length=2.5, width=.6)
    axis.yaxis.grid(color="#e8edf2", linewidth=.5, zorder=0)
    return values


def legend(fig):
    handles = [
        Line2D([], [], color=GLOBAL_COLOR, lw=1.8, label="Lowest identified minimum"),
        Line2D([], [], color=LOCAL_COLOR, lw=.8, ls=LOCAL_DASH, label="Other local minimum"),
        Line2D([], [], color="#5f6d7b", lw=.8, ls=(0, (1, 2.6)), label="Critical order"),
        Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=GLOBAL_COLOR,
               markersize=4, ls="none", label="Coexisting optima"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .012),
               ncols=4, frameon=False, fontsize=8, handlelength=2.4)


def main():
    minima = keyed(read_rows(ROOT / "minima.csv"), lambda row: row["target"])
    events = keyed(read_rows(ROOT / "events.csv"), lambda row: row["target"])
    members = keyed(read_rows(ROOT / "event_members.csv"), lambda row: row["event_id"])
    issues = keyed(read_rows(ROOT / "unresolved.csv"), lambda row: row["target"])
    coverage = keyed(read_rows(ROOT / "targets.csv"), lambda row: row["target"])
    expected = [target_name(w, mu) for mu in range(1, 7) for w in ALL_WEIGHTS]
    missing = [name for name in expected if name not in minima or name not in coverage]
    unresolved = [name for name in expected if name in issues or
                  (name in coverage and coverage[name][0]["status"] == "unresolved")]
    if missing or unresolved:
        raise RuntimeError(f"Missing targets: {missing}; unresolved targets: {unresolved}")

    for variable, name in [(0, "mean"), (1, "sd")]:
        fig, axes = plt.subplots(6, 6, figsize=(11.5, 12), sharex=True, sharey="row")
        fig.subplots_adjust(left=.15, right=.98, top=.94, bottom=.095, wspace=.10, hspace=.20)
        for row, mu in enumerate(range(1, 7)):
            values = []
            for col, weight in enumerate(WEIGHTS):
                label = target_name(weight, mu)
                axis = axes[row, col]
                values.extend(draw(axis, minima[label], events.get(label, []),
                                   issues.get(label, []), members, variable))
                axis.set_xticks([0, .5, 1], ["0", ".5", "1"])
                if row == 0:
                    axis.set_title(rf"$w={weight:.2f}$", fontsize=10, pad=7)
                if col == 0:
                    axis.annotate(rf"$\mu={mu}$", xy=(0, .5), xycoords="axes fraction",
                                  xytext=(-43, 0), textcoords="offset points",
                                  ha="right", va="center", fontsize=10)
            low, high = min(values), max(values)
            pad = .08 * max(high-low, .1)
            axes[row, 0].set_ylim(low-pad, high+pad)
        fig.supxlabel(r"R\'enyi order $\alpha$".replace(r"\'e", "\u00e9"), y=.055, fontsize=10)
        fig.supylabel("Variational mean $m$" if variable == 0 else "Variational standard deviation $s$",
                      x=.012, fontsize=10)
        legend(fig)
        destination = FOLDER / f"appendix_solution_paths_{name}"
        fig.savefig(destination.with_suffix(".pdf"))
        fig.savefig(destination.with_suffix(".png"), dpi=600)
        plt.close(fig)

    with PdfPages(FOLDER / "all_66_solution_paths.pdf") as pdf:
        for mu in range(1, 7):
            fig = plt.figure(figsize=(11.7, 12))
            outer = fig.add_gridspec(4, 3, left=.08, right=.98, top=.93, bottom=.08,
                                     wspace=.30, hspace=.38)
            fig.suptitle(rf"Solution paths, $\mu={mu}$", fontsize=13)
            for index, weight in enumerate(ALL_WEIGHTS):
                label = target_name(weight, mu)
                sub = outer[index // 3, index % 3].subgridspec(2, 1, hspace=.06)
                axes = [fig.add_subplot(sub[0]), fig.add_subplot(sub[1])]
                for variable, axis in enumerate(axes):
                    draw(axis, minima[label], events.get(label, []), issues.get(label, []), members, variable)
                    axis.set_ylabel("$m$" if variable == 0 else "$s$")
                    axis.set_xticks([0, .5, 1])
                axes[0].tick_params(labelbottom=False)
                axes[0].set_title(rf"$w={weight:.2f}$", fontsize=9)
            fig.supxlabel(r"R\'enyi order $\alpha$".replace(r"\'e", "\u00e9"), y=.05)
            legend(fig)
            pdf.savefig(fig)
            plt.close(fig)


if __name__ == "__main__":
    main()
