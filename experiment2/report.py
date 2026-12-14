"""Export numerical results and publication figures from saved records."""

import csv
from itertools import combinations, groupby

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import Normalize
from matplotlib.patches import Patch, Rectangle
import numpy as np

from .model import modality_margin, target_id


def write_table(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or ["target"])
        writer.writeheader()
        writer.writerows(rows)


def tables(directory, records):
    targets, minima, events, members, issues, overlaps = [], [], [], [], [], []
    for key, row in sorted(records.items()):
        w, mu = (v/1000 for v in key)
        common = dict(target=target_id(key), w=w, mu=mu, stage=row["stage"])
        targets.append(dict(**common, status=row["status"], modality=row["modality"],
                            transition_count=sum(e.get("kind") == "transition" for e in row["events"]),
                            audit_outcome=row.get("audit_outcome"),
                            status_before_audit=row.get("status_before_audit"),
                            orders=row.get("orders"), evaluated_orders=row.get("evaluated_orders"),
                            optimizer_attempts=row.get("optimizer_attempts"),
                            elapsed_seconds=row["elapsed_seconds"], flags="; ".join(row["flags"])))
        minima.extend({**p, **common} for p in row["minima"])
        issues.extend(dict(**common, **issue) for issue in row["issues"])
        for branch, group in groupby(sorted(row["minima"], key=lambda p: p["branch"]),
                                     key=lambda p: p["branch"]):
            group = list(group)
            overlaps.append(dict(**common, branch=branch, alpha_min=min(p["alpha"] for p in group),
                                 alpha_max=max(p["alpha"] for p in group),
                                 min_eig_low=min(p["eig_low"] for p in group)))
        for index, event in enumerate(row["events"]):
            if "alpha" not in event:
                continue
            event_id = f"{common['target']}:{index}"
            events.append({**{k: v for k, v in event.items() if k != "members"}, **common, "event_id": event_id,
                           "event_source": event.get("event_source", row["stage"])})
            members.extend({**p, **common, "event_id": event_id, "alpha": event["alpha"],
                            "event_source": event.get("event_source", row["stage"])}
                           for p in event.get("members", []))
    for name, rows in [("targets", targets), ("minima", minima), ("events", events),
                       ("event_members", members), ("unresolved", issues), ("branch_ranges", overlaps)]:
        write_table(directory/(name+".csv"), rows)


def transition_events(record):
    return sorted((e for e in record["events"] if e.get("kind") == "transition"),
                  key=lambda e: e["alpha"])


def brackets(records):
    rows = []
    separations = sorted({mu for _, mu in records})
    for mu in separations:
        selected = sorted((w, r["status"]) for (w, m), r in records.items() if m == mu)
        for (lo, first), (hi, last) in zip(selected, selected[1:]):
            if first != last or "unresolved" in (first, last):
                rows.append(dict(mu=mu/1000, w_left=lo/1000, w_right=hi/1000,
                                 status_left=first, status_right=last, resolved="unresolved" not in (first, last)))
    return rows


def branch_gaps(records, boundary):
    """Summarize sampled overlap, including where a competing branch stops winning."""
    selected = {3000: [], 4000: [], 5000: [], 6000: []}
    for bracket in boundary:
        mu = round(1000 * bracket["mu"])
        if mu in selected:
            selected[mu].append((round(1000 * bracket["w_left"]),
                                 round(1000 * bracket["w_right"])))
    rows = []
    for (w, mu), record in sorted(records.items()):
        if mu not in selected or not any(lo-20 <= w <= hi+20 for lo, hi in selected[mu]):
            continue
        branches = {}
        for point in record["minima"]:
            if point["branch"] == point["symmetry_class"]:
                branches.setdefault(point["branch"], {})[point["alpha"]] = point
        for first, second in combinations(sorted(branches), 2):
            a, b = branches[first], branches[second]
            overlap = sorted(a.keys() & b.keys())
            if not overlap:
                continue
            gap = [a[alpha]["h"]-b[alpha]["h"] for alpha in overlap]
            rows.append(dict(target=target_id((w, mu)), w=w/1000, mu=mu/1000,
                             stage=record["stage"], status=record["status"],
                             branch_a=first, branch_b=second, sampled_overlap_orders=len(overlap),
                             alpha_first=overlap[0], alpha_last=overlap[-1],
                             signed_gap_min=min(gap), signed_gap_max=max(gap),
                             abs_gap_min=min(map(abs, gap)),
                             min_curvature_a=min(p["eig_low"] for p in a.values()),
                             min_curvature_b=min(p["eig_low"] for p in b.values())))
    return rows


def heatmap(fig, ax, grid, field, title, boundary):
    keys = sorted(grid)
    dx, dy = .010, .100
    cmap = plt.get_cmap("viridis")
    maximum = max((transition_events(r)[0][field] for r in grid.values() if transition_events(r)), default=1.)
    norm = Normalize(0, 1 if field == "alpha" else max(maximum, 1e-8))
    for w_int, mu_int in keys:
        w, mu = w_int/1000, mu_int/1000
        record = grid[w_int, mu_int]
        events = transition_events(record)
        color = cmap(norm(events[0][field])) if events else "#e8ebef"
        unresolved = record["status"] == "unresolved"
        ax.add_patch(Rectangle((w-dx/2, mu-dy/2), dx, dy, facecolor=color, linewidth=0,
                               hatch="////" if unresolved else None, edgecolor="#45434d" if unresolved else "none"))
        if len(events) > 1:
            ax.scatter(w, mu, color="white", edgecolor=".25", s=9, zorder=5)
    from scipy.optimize import brentq
    weights = np.linspace(.50, .99, 160)
    critical_mu = [1. if w == .50 else brentq(lambda m: modality_margin(w, m), 1., 6.)
                   for w in weights]
    ax.plot(weights, critical_mu, color="#b02f4e", lw=1.6, label="Target modality boundary")
    for row in boundary:
        if row["resolved"] and row["w_right"]-row["w_left"] <= .00101:
            ax.plot([row["w_left"], row["w_right"]], [row["mu"]]*2,
                    color="#343941", marker="|", markersize=3, lw=.9, zorder=6)
    ax.set(xlim=(.495, .995), ylim=(.95, 6.05), xlabel="Mixture weight $w$", title=title)
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, shrink=.88)


def plot_boundaries(folder, records):
    fields = ["alpha", "abs_jump_m", "abs_jump_s", "normalized_w2", "eig_low", "overlap"]
    labels = [r"$\alpha_c$", r"$|\Delta m|$", r"$|\Delta s|$", "$J$",
              "Smallest scaled Hessian eigenvalue", "Branch overlap in order"]
    with PdfPages(folder/"boundary_diagnostics.pdf") as pdf:
        for mu in (3000, 4000, 5000, 6000):
            fig, axes = plt.subplots(3, 2, figsize=(9, 8), sharex=True, layout="constrained")
            for (w, m), record in sorted(records.items()):
                if m != mu:
                    continue
                for e in transition_events(record):
                    diagnostics = [p["eig_low"] for p in e["members"] if "eig_low" in p]
                    overlap = (e["overlap_end"]-e["overlap_start"] if "overlap_start" in e else None)
                    for axis, field in zip(axes.flat, fields):
                        values = diagnostics if field == "eig_low" else [
                            overlap if field == "overlap" else e[field]]
                        for value in values:
                            if value is not None:
                                axis.scatter(w/1000, value, color="#154e82", s=11)
                if record["status"] == "unresolved":
                    for axis in axes.flat:
                        axis.axvline(w/1000, color="#a85224", lw=.7, alpha=.5,
                                        label="Unresolved target")
            for axis, label in zip(axes.flat, labels):
                axis.set_ylabel(label)
                axis.grid(alpha=.18)
            handles, labels_found = axes[0, 0].get_legend_handles_labels()
            if handles:
                fig.legend(handles[:1], labels_found[:1], loc="outside lower center",
                           frameon=False, fontsize=8)
            fig.supxlabel("Mixture weight $w$")
            fig.suptitle(rf"Boundary diagnostics, $\mu={mu/1000:g}$")
            pdf.savefig(fig)
            plt.close(fig)


def plot_unresolved(folder, records):
    cases = [(key, row) for key, row in sorted(records.items())
             if row["status"] == "unresolved" and row["minima"]][:12]
    if not cases:
        return
    with PdfPages(folder/"ambiguous_paths.pdf") as pdf:
        for key, row in cases:
            fig, axes = plt.subplots(3, 1, figsize=(6.6, 6.6), sharex=True, layout="constrained")
            for _, group in groupby(sorted(row["minima"], key=lambda p: p["branch"]), key=lambda p: p["branch"]):
                branch = sorted(group, key=lambda p: p["alpha"])
                for axis, field in zip(axes, ("m", "s", "h")):
                    axis.plot([p["alpha"] for p in branch], [p[field] for p in branch], ".-", ms=2, lw=.8)
                    axis.set_ylabel({"m": "$m$", "s": "$s$", "h": r"$H_\alpha$"}[field])
            for issue in row["issues"]:
                if "left" in issue and "right" in issue:
                    for axis in axes:
                        axis.axvspan(issue["left"], issue["right"], alpha=.2, color="#a85224")
            axes[-1].set_xlabel("R\u00e9nyi order " + r"$\alpha$")
            w, mu = key
            fig.suptitle(rf"$w={w/1000:.3f},\quad\mu={mu/1000:g}$")
            fig.text(.99, .99, "Amber marks unresolved orders", ha="right", va="top", fontsize=7)
            pdf.savefig(fig)
            plt.close(fig)


def export(directory, records):
    tables(directory, records)
    boundary = brackets(records)
    write_table(directory/"boundary_branch_gaps.csv", branch_gaps(records, boundary))
    write_table(directory/"boundary_brackets.csv", boundary)
    folder = directory/"figures"
    folder.mkdir(exist_ok=True)
    grid = {k: r for k, r in records.items() if k[0] % 10 == 0 and k[1] % 100 == 0}
    plot_heatmaps(folder, grid, boundary)
    plot_boundaries(folder, records)
    plot_unresolved(folder, records)


def plot_heatmaps(folder, grid, boundary):
    plt.rcParams["pdf.fonttype"] = 42
    for name, panels in [("figure2_phase_diagram", [("alpha", r"Critical order $\alpha_c$")]),
                         ("figure3_jump_magnitudes", [("abs_jump_m", r"Mean jump $|\Delta m|$"),
                                                      ("abs_jump_s", r"Scale jump $|\Delta s|$"),
                                                      ("normalized_w2", r"Normalized distance $J$")])]:
        fig, axes = plt.subplots(1, len(panels), figsize=(4.6*len(panels)+.5, 5.0), sharey=True,
                                 squeeze=False, layout="constrained")
        for axis, (field, title) in zip(axes[0], panels):
            heatmap(fig, axis, grid, field, title, boundary)
        axes[0, 0].set_ylabel(r"Component separation $\mu$")
        handles, _ = axes[0, 0].get_legend_handles_labels()
        handles.append(Patch(facecolor="#e8ebef", label="No discontinuity detected"))
        if any(row["status"] == "unresolved" for row in grid.values()):
            handles.append(Patch(facecolor="white", edgecolor="#45434d", hatch="////", label="Unresolved"))
        if any(row["resolved"] and row["w_right"]-row["w_left"] <= .00101 for row in boundary):
            from matplotlib.lines import Line2D
            handles.append(Line2D([], [], color="#343941", marker="|", label="Numerical regime bracket"))
        if any(len(transition_events(row)) > 1 for row in grid.values()):
            from matplotlib.lines import Line2D
            handles.append(Line2D([], [], color="white", markeredgecolor=".25", marker="o",
                                  linestyle="none", label="Multiple transitions"))
        legend_columns = 2 if len(panels) == 1 else 3
        fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), legend_columns),
                   frameon=False, fontsize=8)
        fig.savefig(folder/(name+".pdf"))
        fig.savefig(folder/(name+".png"), dpi=450)
        plt.close(fig)
