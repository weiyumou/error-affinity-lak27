"""The paper's Part 2 figures, drawn from one saved Part 2 run into the figures directory:
the practice curves of the main model, the same curves under the model without the design's
controls (a straight line in T, no session or position intercepts), and each measure's
change in the z-score from the first to the twelfth trial.

It reads the CSVs the named run wrote and never recomputes a statistic, so each figure can
only show what the run's reports already say.

Usage:
    python scripts/paper/figures_part2.py [results] [--run flash-3_8-blind-v3] [--out DIR]
        [--only curves curves_unadjusted effects]
"""

import argparse
import sys
import tempfile
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parents[1] / "prepare"))
sys.path.insert(0, str(Path(__file__).parents[1] / "eval" / "shared"))
import build_frames as frame
from observations import CONDITIONS, MEASURES

JEV = "Jev closeness"

# One style per condition, fixed across every figure, so the four stay apart without colour: the
# spacing sets the hue (blue or orange), the variability the shade (dark or medium, never so light
# that a line fades on white), and each condition has its own line pattern and filled marker.
STYLE = {"spaced, low variability": ("#08519c", "-"), "spaced, high variability": ("#3a8cc8", (0, (5, 1.5, 1.2, 1.5))),
         "massed, low variability": ("#a63603", (0, (4, 1.8))), "massed, high variability": ("#e6550d", (0, (1.1, 1.0)))}
MARKER = {"spaced, low variability": "o", "spaced, high variability": "^",
          "massed, low variability": "s", "massed, high variability": "D"}
# The paper's order of the four conditions in a legend or a table: massed before spaced, low before high.
ORDER = [f"{spacing}, {variability} variability" for spacing in ("massed", "spaced") for variability in ("low", "high")]
GRID = {"color": "0.85", "lw": 0.6}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "0.4", "axes.linewidth": 0.6, "pdf.fonttype": 42})


# Only the PDF goes into the paper's figures directory; a PNG for checking the layout by
# eye goes to a scratch directory, so the figures directory carries one file per figure.
PREVIEW = Path(tempfile.gettempdir()) / "error-affinity-figures" / "part2"
# The saved size in inches of the full-width figures (the practice curves and the effects), which
# the paper sets at the same width, so they print at the same height and type size.
WIDE = (6.92, 2.34)


def save(fig, out: Path, name: str, size: tuple[float, float] | None = None):
    """Write the figure cropped to its content or, given ``size`` in inches, on a page of exactly that
    size centred on the content."""
    bbox = "tight"
    if size:
        content = fig.get_tightbbox(fig.canvas.get_renderer())
        if content.width > size[0] or content.height > size[1]:
            raise ValueError(f"{name}: content of {content.width:.2f} x {content.height:.2f} in does not fit {size}")
        bbox = matplotlib.transforms.Bbox.from_bounds(content.x0 - (size[0] - content.width) / 2,
                                                      content.y0 - (size[1] - content.height) / 2, *size)
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches=bbox)
    fig.savefig(PREVIEW / f"{name}.png", dpi=300, bbox_inches=bbox)
    plt.close(fig)
    print(f"wrote {out / name}.pdf (preview {PREVIEW / name}.png)")


def draw_curves(ax, curves: pd.DataFrame, outcome: str, conditions=CONDITIONS, points: bool = True,
                linestyle: str | None = None):
    """One outcome's adjusted curve per condition, with its band and, optionally, the observed means.
    The legend handle carries the condition's line and marker together."""
    for condition in conditions:
        color, style = STYLE[condition]
        shape = MARKER[condition]
        size = {"D": 7, "^": 14}.get(shape, 10)   # matplotlib's diamond looks larger, its triangle smaller
        rows = curves[curves.outcome.eq(outcome) & curves.condition.eq(condition)].sort_values("opportunity")
        ax.plot(rows.opportunity, rows.adjusted_mean, color=color, linestyle=linestyle or style, lw=1.6)
        ax.fill_between(rows.opportunity, rows.low, rows.high, color=color, alpha=.12, lw=0)
        if points:
            ax.scatter(rows.opportunity, rows.observed_mean, marker=shape, s=size, color=color, edgecolors="white",
                       linewidths=0.3, zorder=3)
        ax.plot([], [], color=color, linestyle=linestyle or style, lw=1.6, marker=shape if points else None,
                ms=np.sqrt(size) + 0.3, mec="white", mew=0.3, label=condition)
    ax.set_xticks([1, 3, 6, 9, 12])
    ax.set_xlabel("Opportunity T on the standard")
    ax.grid(axis="y", **GRID)


def curves_figure(curves: pd.DataFrame, out: Path, name: str = "curves"):
    """Correctness, the explicit non-answer percentage and the Jev closeness z-score along the clock."""
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 2.2))
    for ax, (outcome, title, ylabel) in zip(axes, [
            ("Correctness", "Correctness", "Adjusted probability"),
            ("Explicit non-answer", "Explicit non-answers among\nnon-blank incorrect responses", "Adjusted probability"),
            (f"{JEV} z-score", "Jev closeness among\nsubstantive errors", "z-score among\nthe question's errors")]):
        draw_curves(ax, curves, outcome)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
    axes[2].axhline(0, color="0.5", lw=0.6, ls=":")
    handles = dict(zip(*axes[0].get_legend_handles_labels()[::-1]))
    fig.legend([handles[c] for c in ORDER], ORDER, frameon=False, loc="lower center", ncol=4, handlelength=3.2,
               bbox_to_anchor=(.5, -.06))
    fig.tight_layout(w_pad=1.2)
    save(fig, out, name, WIDE)


def effects_figure(effects: pd.DataFrame, out: Path):
    """Each measure's adjusted change in the within-question
    z-score of substantive errors from the first to the twelfth trial, with its 95% interval, a
    point per condition in the colour and marker of the practice curves."""
    e = effects[effects.variant.eq("main") & effects["from"].eq(1) & effects["to"].eq(12)].set_index(["outcome", "condition"])
    fig, ax = plt.subplots(figsize=(7.04, 2.12))   # so its content fills WIDE as the practice curves do
    x = np.arange(len(MEASURES))
    for j, condition in enumerate(ORDER):
        rows = e.loc[[(f"{m} z-score", condition) for m in MEASURES]]
        shape = MARKER[condition]
        ax.errorbar(x + (j - 1.5) * 0.17, rows.change, yerr=[rows.change - rows.low, rows.high - rows.change],
                    fmt=shape, ms={"D": 3.4, "^": 4.4}.get(shape, 3.8), mec="white", mew=0.3,
                    color=STYLE[condition][0], elinewidth=1.0, capsize=0, label=condition)
    ax.axhline(0, color="0.35", lw=0.8, zorder=0)
    ax.set_xticks(x)
    ax.set_xticklabels(list(MEASURES))
    ax.set_xlim(-0.5, len(MEASURES) - 0.5)
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    ax.set_title("Changes in standardized error affinity for substantive errors (12th trial − 1st trial)")  # noqa: RUF001 -- a true minus sign
    ax.set_ylabel("Change in z-score")
    fig.legend(frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(.5, -.1))
    fig.tight_layout()
    save(fig, out, "effects", WIDE)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", nargs="?", type=Path, default=frame.RESULTS)
    p.add_argument("--run", default="flash-3_8-blind-v3", help="the named practice-curve run under <root>/part2")
    p.add_argument("--out", type=Path, default=Path("figures/part2"))
    p.add_argument("--only", nargs="+", choices=["curves", "curves_unadjusted", "effects"],
                   help="draw only these figures")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    run = a.root / "part2" / a.run
    draw = set(a.only or ["curves", "curves_unadjusted", "effects"])
    curves = pd.read_csv(run / "adjusted_curves.csv")
    if "curves" in draw:
        curves_figure(curves[curves.variant.eq("main")], a.out)
    if "curves_unadjusted" in draw:
        curves_figure(curves[curves.variant.eq("unadjusted")], a.out, "curves_unadjusted")
    if "effects" in draw:
        effects_figure(pd.read_csv(run / "effects.csv"), a.out)


if __name__ == "__main__":
    main()
