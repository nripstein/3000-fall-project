"""Publication plots generated from saved branch and event tables."""

from itertools import groupby
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from ..run import read_rows
from .objective import Target, evaluate

COLORS = plt.get_cmap("tab10").colors


def keyed(rows, key):
    return {value: list(group) for value, group in groupby(sorted(rows, key=key), key=key)}


GLOBAL_COLOR = "#154e82"
LOCAL_COLOR = "#7c8794"
LOCAL_DASH = (0, (4, 3))
FIGURE1_TITLES = {
    "w50_mu3": "(a) Symmetric discontinuity",
    "w80_mu3": "(b) Asymmetric discontinuity",
    "w50_mu1": "(c) Small separation",
    "w99_mu6": "(d) Highly imbalanced mixture",
}


def displayed_mean(value, absolute):
    value = float(value)
    return (abs(value) if abs(value) >= 1e-10 else 0.) if absolute else value


def path_runs(rows, events, issues, absolute, event_members):
    """Return continuous runs of a single status and saved coexistence points."""
    orders = {alpha: index for index, alpha in enumerate(sorted({float(p["alpha"]) for p in rows}))}
    gaps = [(float(issue["left"]), float(issue["right"])) for issue in issues]
    transitions = [event for event in events if event["kind"] == "transition"]
    crossings = {float(event["alpha"]): {} for event in transitions}
    for event in transitions:
        for point in event_members.get(event["event_id"], []):
            # The positive representative carries the reflected symmetry class.
            if absolute and float(point["m"]) < -1e-10:
                continue
            crossings[float(event["alpha"])][point["branch"]] = point

    # A reflected pair represents one displayed path. Either signed solution
    # being a numerical winner makes the absolute-mean path a winner.
    best_classes = {(p["alpha"], p["symmetry_class"] if absolute else p["branch"])
                    for p in rows if p["best"] == "True"}
    runs = []
    for branch, group in keyed(rows, lambda row: row["branch"]).items():
        group = [p for p in group if not absolute or p["branch"] == p["symmetry_class"]]
        group.sort(key=lambda p: float(p["alpha"]))
        if not group:
            continue
        x = np.array([float(p["alpha"]) for p in group])
        points = np.array([[displayed_mean(p["m"], absolute), float(p["s"])] for p in group])
        best = [(p["alpha"], branch) in best_classes for p in group]
        members = [crossings.get(alpha, {}).get(branch) for alpha in x]
        for i, member in enumerate(members):
            if member is not None:
                points[i] = displayed_mean(member["m"], absolute), float(member["s"])

        blocks = []
        covered = set()
        for i, (left, right) in enumerate(zip(x, x[1:])):
            if orders[right] != orders[left] + 1:
                continue
            if any(lo < right and hi > left for lo, hi in gaps):
                continue
            member_left, member_right = members[i:i+2]
            # Coexisting points have a side-specific status on the incident edge.
            left_best = member_left["order_right"] == "True" if member_left else best[i]
            right_best = member_right["order_left"] == "True" if member_right else best[i+1]
            if left_best != right_best:
                continue
            if blocks and blocks[-1][1:] == (i, left_best):
                blocks[-1] = (blocks[-1][0], i+1, left_best)
            else:
                blocks.append((i, i+1, left_best))
            if best[i] == left_best or member_left:
                covered.add(i)
            if best[i+1] == right_best or member_right:
                covered.add(i+1)

        blocks.extend((i, i, best[i]) for i in range(len(x))
                      if i not in covered and members[i] is None)
        for start, end, winning in blocks:
            runs.append((branch, winning, x[start:end+1], points[start:end+1]))
    return runs, crossings


def path_pair(axes, rows, events, issues, absolute, event_members=None, *,
              show_local=True, publication=False):
    runs, crossings = path_runs(rows, events, issues, absolute, event_members or {})
    for branch, winning, x, points in sorted(runs, key=lambda run: run[1]):
        if not winning and not show_local:
            continue
        branch_color = COLORS[int(branch) % len(COLORS)]
        color = (GLOBAL_COLOR if winning else LOCAL_COLOR) if publication else branch_color
        width = (2.45 if winning else 1.) if publication else 1.25
        for column, axis in enumerate(axes):
            axis.plot(x, points[:, column], color=color, lw=width,
                      linestyle="-" if winning else LOCAL_DASH,
                      solid_capstyle="round", dash_capstyle="butt", zorder=4 if winning else 2,
                      marker="o" if len(x) == 1 else None, markersize=2.3)
    for column, axis in enumerate(axes):
        for order, members in crossings.items():
            axis.axvline(order, color="#5f6d7b", lw=.9, ls=(0, (1, 2.6)), zorder=1)
            if publication and members:
                values = [displayed_mean(p["m"], absolute) if column == 0 else float(p["s"])
                          for p in members.values()]
                axis.scatter([order] * len(values), values, s=35, facecolor="white",
                             edgecolor=GLOBAL_COLOR, linewidth=1.45, zorder=5)
            if publication and column == 0:
                # Place labels inside the plot, on the side with more room.
                offset = -5 if order > .65 else 5
                axis.annotate(rf"$\alpha_c = {order:.4f}$", (order, .974),
                              xycoords=axis.get_xaxis_transform(), xytext=(offset, 0),
                              textcoords="offset points", ha="right" if offset < 0 else "left",
                              va="top", fontsize=8.3, color="#394959", zorder=6,
                              bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.3})
        for issue in issues:
            left, right = float(issue["left"]), float(issue["right"])
            if left == right:
                axis.axvline(left, color="#c99143", alpha=.35, lw=.7)
            else:
                axis.axvspan(left, right, color="#c99143", alpha=.2)
        axis.set(xlim=(0, 1), ylabel=("$|m|$" if absolute else "$m$") if column == 0 else "$s$")
        if publication:
            # Shared limits across versions keep the scientific comparison direct.
            values = [point for _, _, _, coords in runs for point in coords[:, column]]
            values.extend(displayed_mean(p["m"], absolute) if column == 0 else float(p["s"])
                          for members in crossings.values() for p in members.values())
            lower, upper = min(values), max(values)
            pad = .11 * (upper - lower)
            if pad:
                axis.set_ylim(lower - pad, upper + (2 * pad if crossings and column == 0 else pad))
            axis.spines[["top", "right"]].set_visible(False)
            axis.spines[["left", "bottom"]].set_color("#7d8790")
            axis.spines[["left", "bottom"]].set_linewidth(.65)
            axis.tick_params(length=3, width=.65)
            axis.yaxis.grid(color="#e8edf2", linewidth=.65, zorder=0)
    if absolute and all(abs(float(row["m"])) < 1e-10 for row in rows):
        axes[0].set(ylim=(-.05, .05), yticks=[0])


def figure1(folder, minima, events, members, issues):
    chosen = [label for label in FIGURE1_TITLES if label in minima]
    if not chosen:
        return
    styles = {"pdf.fonttype": 42, "font.size": 9, "axes.labelsize": 9.5,
              "xtick.labelsize": 8, "ytick.labelsize": 8, "text.color": "#263746"}
    for suffix, show_local in [("global", False), ("global_local", True)]:
        with plt.rc_context(styles):
            fig, axes = plt.subplots(2, len(chosen), squeeze=False, sharex=True,
                                     layout="constrained", figsize=(11.7, 4.75))
            fig.get_layout_engine().set(w_pad=.12, h_pad=.08, hspace=.06)
            for column, label in enumerate(chosen):
                rows = minima[label]
                weight, mu = float(rows[0]["w"]), float(rows[0]["mu"])
                path_pair(axes[:, column], rows, events.get(label, []), issues.get(label, []),
                          weight == .5, members, show_local=show_local, publication=True)
                title = FIGURE1_TITLES[label]
                parameters = rf"$w = {weight:.2f},\quad \mu = {mu:g}$"
                axes[0, column].set_title(title + "\n" + parameters, fontsize=10.5,
                                          linespacing=1.5, pad=8, loc="left")
                axes[1, column].set_xticks([0, .25, .5, .75, 1], ["0", ".25", ".5", ".75", "1"])
                axes[1, column].set_xlabel(r"Rényi order $\alpha$")
            handles = [Line2D([], [], color=GLOBAL_COLOR, lw=2.45, label="Lowest identified minimum")]
            if show_local:
                handles.append(Line2D([], [], color=LOCAL_COLOR, lw=1., ls=LOCAL_DASH,
                                      label="Nonglobal local minimum"))
            if any(event["kind"] == "transition" for label in chosen
                   for event in events.get(label, [])):
                handles.append(Line2D([], [], marker="o", markerfacecolor="white",
                                      markeredgecolor=GLOBAL_COLOR, markeredgewidth=1.45,
                                      ls="none", label="Coexisting optima"))
            fig.legend(handles=handles, loc="outside lower center", ncols=len(handles),
                       frameon=False, handlelength=2.8)
            stem = folder / ("figure1_paths_" + suffix)
            fig.savefig(stem.with_suffix(".pdf"))
            fig.savefig(stem.with_suffix(".png"), dpi=600)
            plt.close(fig)


def path_legend(fig):
    handles = [Line2D([], [], color=".25", linestyle="-", label="Lowest identified minimum"),
               Line2D([], [], color=".25", linestyle="--", label="Other local minimum")]
    fig.legend(handles=handles, loc="outside upper center", ncols=2, frameon=False)


def save(fig, folder, name):
    fig.savefig(folder / (name + ".pdf"))
    plt.close(fig)


def event_plots(folder, key, rows, event, members, nodes):
    target = Target(float(event["w"]), float(event["mu"]))
    critical, lo, hi = map(float, (event["alpha"], event["left"], event["right"]))
    branches = {int(row["branch"]) for row in members}
    competing = [int(row["branch"]) for row in members if target.w != .5 or float(row["m"]) >= -1e-7]
    fig, (ax, gap_ax) = plt.subplots(2, 1, layout="constrained", sharex=True, figsize=(6.4, 5.2))
    by_order = {}
    for branch, group in keyed(rows, lambda row: int(row["branch"])).items():
        if branch not in branches or (target.w == .5 and group[0]["branch"] != group[0]["symmetry_class"]):
            continue
        x = [float(p["alpha"]) for p in group]
        y = [float(p["h"]) for p in group]
        ax.plot(x, y, color=COLORS[branch % len(COLORS)], label=f"Branch {branch}")
        for order, value in zip(x, y):
            by_order.setdefault(order, {})[branch] = value
    ax.legend(frameon=False)
    ax.set_ylabel("Rescaled divergence")
    if len(competing) >= 2:
        first, second = competing[:2]
        shared = [(order, values[first]-values[second]) for order, values in sorted(by_order.items())
                  if first in values and second in values]
        if shared:
            gap_ax.plot(*zip(*shared), color=".2")
        gap_ax.set_ylabel(f"Branch {first} − {second}")
    gap_ax.axhline(0, color=".65", lw=.8)
    for axis in (ax, gap_ax):
        axis.axvline(critical, color=".55", lw=.8)
    gap_ax.set_xlabel("Rényi order α")
    ax.set_title(f"w = {target.w:g}, μ = {target.mu:g}   ·   α = {critical:.7f}")
    save(fig, folder, "figure2_" + key)

    if event["kind"] != "transition":
        return
    event_orders = [lo, critical, hi]
    left_rows = [p for p in rows if float(p["alpha"]) < critical and p["source"] != "crossing_side"]
    right_rows = [p for p in rows if float(p["alpha"]) > critical and p["source"] != "crossing_side"]
    if left_rows and right_rows:
        event_orders[0] = max(float(p["alpha"]) for p in left_rows)
        event_orders[2] = min(float(p["alpha"]) for p in right_rows)
    relevant = [row for row in rows if float(row["alpha"]) in event_orders] + members
    means = np.linspace(min(float(p["m"]) for p in relevant)-1.,
                        max(float(p["m"]) for p in relevant)+1., 91)
    logs = np.linspace(min(np.log(float(p["s"])) for p in relevant)-.45,
                       max(np.log(float(p["s"])) for p in relevant)+.45, 81)
    cache = folder / ("landscape_" + key + ".npz")
    if cache.exists():
        saved = np.load(cache)
        means, logs, values = (saved[name] for name in ("means", "logs", "values"))
    else:
        values = np.array([[[evaluate(target, order, (m, log_s), nodes=nodes, hessian=False).value
                            for m in means] for log_s in logs] for order in event_orders])
        np.savez_compressed(cache, means=means, logs=logs, orders=event_orders, values=values)
    low, high = values.min(), np.quantile(values, .75)
    levels = low + (high-low) * np.geomspace(.003, 1, 14)
    fig, axes = plt.subplots(1, 3, sharex=True, sharey=True, figsize=(11, 3.5), layout="constrained")
    for axis, order, surface, label in zip(axes, event_orders, values, ("Before", "Coexistence", "After")):
        axis.contour(means, logs, surface, levels=levels, cmap="viridis")
        for p in rows:
            if float(p["alpha"]) != order:
                continue
            best = p["best"] == "True"
            axis.scatter(float(p["m"]), np.log(float(p["s"])), marker="*" if best else "o",
                         s=105 if best else 22, color="#ad432d" if best else "#324252",
                         edgecolors="white", linewidths=.45)
        axis.set(title=f"{label} · α = {order:.7f}", xlabel="m")
    axes[0].set_ylabel("log s")
    save(fig, folder, "figure3_" + key)

    fig, ax = plt.subplots(figsize=(6.4, 3.6), layout="constrained")
    extent = max(target.mu+4, *(abs(float(p["m"]))+4*float(p["s"]) for p in members))
    x = np.linspace(-extent, extent, 801)
    ax.plot(x, np.exp(target.log_density(x)), "--", color=".25", label="Target mixture")
    for i, p in enumerate(members):
        m, s = map(float, (p["m"], p["s"]))
        ax.plot(x, np.exp(-.5*((x-m)/s)**2)/(np.sqrt(2*np.pi)*s),
                color=COLORS[i % len(COLORS)], label=f"m = {m:.3f}, s = {s:.3f}")
    ax.set(xlabel="x", ylabel="Density", title=f"Coexistence at α = {critical:.7f}")
    ax.legend(frameon=False)
    save(fig, folder, "figure4_" + key)


def plot(directory, *, figure1_only=False):
    folder = directory / "figures"
    folder.mkdir(exist_ok=True)
    minima = keyed(read_rows(directory / "minima.csv"), lambda row: row["target"])
    events = keyed(read_rows(directory / "events.csv"), lambda row: row["target"])
    members = keyed(read_rows(directory / "event_members.csv"), lambda row: row["event_id"])
    issues = keyed(read_rows(directory / "unresolved.csv"), lambda row: row["target"])
    coverage = keyed(read_rows(directory / "targets.csv"), lambda row: float(row["mu"]))
    nodes = json.loads((directory / "manifest.json").read_text())["config"]["nodes"]
    primary = ["w50_mu3", "w80_mu3"]
    figure1(folder, minima, events, members, issues)
    if figure1_only:
        return
    for label in primary:
        if label in minima:
            for event in events.get(label, []):
                key = event["event_id"].replace(":", "_")
                event_plots(folder, key, minima[label], event, members[event["event_id"]], nodes)
    for mu, group in coverage.items():
        group.sort(key=lambda row: float(row["w"]))
        columns = 3
        bands = (len(group)+columns-1)//columns
        fig, axes = plt.subplots(2*bands, columns, squeeze=False, sharex=True,
                                 figsize=(10, 3.4*bands), layout="constrained")
        for i, row in enumerate(group):
            label = row["target"]
            band, column = divmod(i, columns)
            pair = axes[2*band:2*band+2, column]
            path_pair(pair, minima.get(label, []), events.get(label, []), issues.get(label, []),
                      float(row["w"]) == .5, members)
            status = " · unresolved" if row["status"] == "unresolved" else ""
            pair[0].set_title(f"w = {float(row['w']):g} · events {row['transition_count']}{status}")
        for i in range(len(group), columns*bands):
            band, column = divmod(i, columns)
            for axis in axes[2*band:2*band+2, column]:
                axis.set_axis_off()
        fig.supxlabel("Rényi order α")
        fig.suptitle(f"Solution paths at μ = {mu:g}")
        path_legend(fig)
        save(fig, folder, f"supplement_mu{mu:g}")
