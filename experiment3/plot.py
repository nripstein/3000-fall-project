"""Plot the excess divergence around the two archived branch switches."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

from experiment3.run import ROOT, Target, gap_curve, records, switching_paths


def main():
    minima = records("minima.csv")
    events = records("event_members.csv")
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.65))
    fig.subplots_adjust(left=0.13, right=0.98, bottom=0.30, top=0.86, wspace=0.32)
    panels = (
        ("w50_mu3", "(a) 50/50 mixture", 0.36, 0.1),
        ("w80_mu3", "(b) 80/20 mixture", 0.014, 0.004),
    )
    styles = ((0.05, "#286196", "-"), (0.005, "#a54913", "--"))

    for ax, (name, title, upper, step) in zip(axes, panels):
        rows = [r for r in minima if r["target"] == name and r["best"] == "True"]
        target = Target(float(rows[0]["w"]), float(rows[0]["mu"]))
        event = [r for r in events if r["target"] == name]
        center, left, right = switching_paths(rows, event, target.w == 0.5)
        ax.axvline(0, color="0.4", linestyle=":", linewidth=1, zorder=1)
        for width, color, style in styles:
            orders, gaps = gap_curve(target, center, width, left, right, 512)
            ax.plot(orders - center, gaps, color=color, linestyle=style,
                    linewidth=1.9, label=f"{width:g}")
        ax.set(title=title, xlim=(-0.029, 0.029), ylim=(-0.025 * upper, upper),
               xticks=(-0.02, -0.01, 0, 0.01, 0.02))
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.grid(axis="y", color="0.90", linewidth=0.6)
        ax.set_axisbelow(True)
        ax.spines[["right", "top"]].set_visible(False)

    fig.supylabel("Excess R\u00e9nyi divergence", x=0.025, y=0.58, fontsize=10)
    fig.supxlabel(r"Order relative to switch, $\alpha-\alpha_c$", y=0.13, fontsize=10)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, [f"Width {label}" for label in labels],
               loc="lower center", ncol=2, frameon=False)
    output = ROOT / "output/pdf"
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(output / f"figure4_amortization_gap.{extension}", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
