"""Plot objective landscapes for the smallest and weakest audited crossings."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from experiment1.run import read_rows
from experiment1.src.objective import Target, evaluate
from .report import write_table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validated", type=Path)
    args = parser.parse_args()
    folder = args.validated/"figures"
    events = {r["event_id"]: r for r in read_rows(args.validated/"events.csv")
              if r["event_source"] == "shifted_boundary_audit" and r["kind"] == "transition"}
    members = {}
    for row in read_rows(args.validated/"event_members.csv"):
        if row["event_id"] in events:
            members.setdefault(row["event_id"], []).append(row)
    smallest = min(events, key=lambda k: float(events[k]["normalized_w2"]))
    weakest = min(events, key=lambda k: min(float(p["eig_low"]) for p in members[k]))
    selected = list(dict.fromkeys((smallest, weakest)))
    plt.rcParams["pdf.fonttype"] = 42
    metadata = []
    with PdfPages(folder/"audited_crossing_landscapes.pdf") as pdf:
        for event_id in selected:
            event = events[event_id]
            w, mu, alpha = (float(event[name]) for name in ("w", "mu", "alpha"))
            target = Target(w, mu)
            group = members[event_id]
            first = next(p for p in group if p["order_left"] == "True")
            last = next(p for p in group if p["order_right"] == "True")
            a, b = (np.array([float(p["m"])/target.scale, np.log(float(p["s"]))])
                    for p in (first, last))
            center = (a+b)/2
            along = b-a
            normal = np.array([-along[1], along[0]])
            scales = np.array([target.scale, 1.])
            reference = min(float(first["h"]), float(last["h"]))

            def excess(t, v):
                return evaluate(target, alpha, (center+t*along+v*normal)*scales,
                                nodes=384, hessian=False).value-reference

            x = np.linspace(-.85, .85, 121)
            y = np.linspace(-.045, .045, 101)
            values = np.array([[excess(t, v) for t in x] for v in y])
            midpoint = excess(0., 0.)
            level_scale = max(midpoint, 1e-13)
            levels = level_scale*np.array([.01, .04, .15, .4, .8, 1.5, 3., 8., 20.])
            fig, (ax, section) = plt.subplots(2, 1, figsize=(7.3, 5.8),
                                             layout="constrained", sharex=True)
            ax.contour(x, y, values, levels=levels, cmap="viridis")
            ax.axhline(0, color=".45", ls="--", lw=.8)
            ax.scatter([-.5, .5], [0, 0], facecolors="white", edgecolors="#154e82", zorder=3,
                       label="Coexisting minima")
            ax.legend(loc="upper right", facecolor="white", edgecolor="none", framealpha=.95)
            ax.set_ylabel("Transverse coordinate")
            section.plot(x, [excess(t, 0)/level_scale for t in x], color="#154e82")
            section.scatter([-.5, .5], [excess(-.5, 0)/level_scale, excess(.5, 0)/level_scale],
                            facecolors="white", edgecolors="#154e82", zorder=3)
            section.set(xlabel=r"Coordinate along the line joining the fits",
                        ylabel="Section excess / midpoint excess")
            fig.suptitle(rf"$w={w:.3f},\quad \mu={mu:g},\quad \alpha_c={alpha:.10f}$")
            pdf.savefig(fig)
            plt.close(fig)
            metadata.append(dict(event_id=event_id, w=w, mu=mu, alpha=alpha,
                                 normalized_w2=event["normalized_w2"],
                                 midpoint_excess=midpoint, objective_floor=reference,
                                 gauss_legendre_node_budget=384))
    write_table(args.validated/"landscape_sections.csv", metadata)


if __name__ == "__main__":
    main()
