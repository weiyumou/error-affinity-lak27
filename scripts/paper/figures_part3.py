"""The paper's two Part 3 figures, drawn from the two saved Part 3 runs into the figures
directory: the held-out log loss of each model of a student's history on a standard when forecasting
their next practice outcome (prediction.pdf), and the affinity coefficient at four distances from the
error (coefficients.pdf).

It reads the CSVs the runs wrote and never recomputes a statistic, so the figures can only show what
the runs' reports already say.

Usage:
    python scripts/paper/figures_part3.py [results] [--run flash-3_8-blind-session8-v2]
        [--retention retention-flash-3_8-blind-v2] [--out figures/part3]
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
from observations import MEASURES

CONTROL = "PFA + recency + kinds"
# The ladder of models up to the control, each one the model before it plus a block of terms.
LADDER = {"AFM": "AFM", "PFA": "PFA", "PFA + recency": "+ recency", CONTROL: "+ kinds\n(control)"}
# The two variants: filled circles without student intercepts, open squares with them, so they stay
# apart in greyscale. The ladder is grey and the measures blue, as in the reliability figure.
VARIANTS = {"pooled": ("Without student intercepts", "o", True), "student_effects": ("With student intercepts", "s", False)}
SHADES = {"ladder": "0.4", "measures": "#34588c"}
# The four distances from the error, near to far: the next practice outcome in blue, the tests in
# orange, each with its own fill and pattern.
DISTANCES = {"same session": ("Same session (minutes)", "#08519c", None, "white"),
             "earlier session": ("Earlier session (days)", "#6baed6", None, "white"),
             "post-test": ("Posttest", "#fdae6b", "////", "#a63603"),
             "delayed post-test": ("Delayed posttest", "#e6550d", "xxxx", "#7f2704")}
GRID = {"color": "0.85", "lw": 0.6}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "0.4", "axes.linewidth": 0.6, "pdf.fonttype": 42})


# Only the PDF goes into the paper's figures directory; a PNG for checking the layout by
# eye goes to a scratch directory, so the figures directory carries one file per figure.
PREVIEW = Path(tempfile.gettempdir()) / "error-affinity-figures" / "part3"


def save(fig, out: Path, name: str, bbox):
    """Write the part of the figure inside ``bbox``, in inches."""
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches=bbox)
    fig.savefig(PREVIEW / f"{name}.png", dpi=300, bbox_inches=bbox)
    print(f"wrote {out / name}.pdf (preview {PREVIEW / name}.png)")


def prediction_figure(metrics: pd.DataFrame, near: pd.DataFrame, far: pd.DataFrame, out: Path):
    """Two figures, drawn as the two panels of one and saved apart so that their axes share their left
    and right edges; each is saved with the other panel hidden, so its PDF holds only its own panel.
    Top (prediction): the held-out log loss of the next practice outcome on every test response, for
    the ladder of models up to the control (left of the dashed line) and each measure added to the
    control, without and with student intercepts. Bottom (coefficients): each measure's coefficient per
    question spread, with student intercepts and its two-way clustered interval, at the next practice
    outcome when the last error fell in the same session or an earlier one, and at the two posttests."""
    labels = list(MEASURES)
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(7.0, 4.1))

    # Top: the forecast of the next outcome. Points, not bars, as the axis does not start at zero; each
    # value is written above (without student intercepts) or below (with them) its point.
    x = len(LADDER) + 0.5 + np.arange(len(labels))   # the ladder sits at 0 to 3
    rows = metrics[metrics.subset.eq("all")]
    for variant, (name, marker, filled) in VARIANTS.items():
        r = rows[rows.variant.eq(variant)].set_index("model").log_loss
        for group, models, pos in [("ladder", list(LADDER), np.arange(len(LADDER))), ("measures", labels, x)]:
            v, color = r.loc[models].to_numpy(), SHADES[group]
            top.plot(pos, v, marker=marker, ms=4, mew=0.9, color=color, mfc=color if filled else "white",
                     ls="none", label=name if group == "measures" else None)
            for p, y in zip(pos, v):
                top.annotate(f"{y:.4f}", (p, y), xytext=(0, 3.5 if filled else -3.5), textcoords="offset points",
                             ha="center", va="bottom" if filled else "top", fontsize=5.4, color="0.2")
        # The control's loss, carried across the measures.
        top.plot([len(LADDER) - 1, x[-1] + 0.5], [r[CONTROL]] * 2, color=SHADES["ladder"], lw=0.6, ls=":", zorder=1)
    top.axvline((len(LADDER) - 1 + x[0]) / 2, color="0.45", lw=0.8, ls="--")   # halfway between the models beside it
    top.set_xticks([*range(len(LADDER)), *x])
    top.set_xticklabels([*LADDER.values(), *(k.replace(" ", "\n", 1) for k in labels)], fontsize=6.8)
    top.set_xlim(-0.55, x[-1] + 0.55)
    top.set_ylim(0.52, 0.59)
    top.set_ylabel("Held-out log loss")
    top.set_title("Next-outcome prediction loss across all models during practice")
    top.legend(loc="upper right", frameon=False)

    # Bottom: the coefficient at four distances from the error.
    width, gap = 0.19, 0.02
    x = np.arange(len(labels))
    split = near[near.variant.eq("student_effects") & near.model.str.endswith(" by session")].set_index("term")
    tests = far[far.variant.eq("student_effects") & far.model.isin(labels)].set_index(["outcome", "term"])
    for k, (distance, (name, color, hatch, edge)) in enumerate(DISTANCES.items()):
        if distance in ("same session", "earlier session"):
            s = split.loc[[f"{m}: {distance}" for m in labels]]
        else:
            s = tests.loc[[(distance, m) for m in labels]]
        pos, value = x + (k - 1.5) * (width + gap), s.coefficient.to_numpy()
        bottom.bar(pos, value, width, color=color, edgecolor=edge, lw=0.7 if hatch else 0.6, hatch=hatch, label=name)
        bottom.errorbar(pos, value, yerr=[value - s.low.to_numpy(), s.high.to_numpy() - value], fmt="none", ecolor="0.25",
                        elinewidth=0.8, capsize=1.4)
    bottom.axhline(0, color="0.35", lw=0.8)
    bottom.set_xticks(x)
    bottom.set_xticklabels([k.replace(" ", "\n", 1) for k in labels], fontsize=6.8)
    bottom.set_xlim(-0.55, x[-1] + 0.55)
    bottom.set_ylim(-0.05, 0.16)
    bottom.set_ylabel("Increase in log-odds per unit")
    # The symbol in the paper's Times math (STIX is its matplotlib match); the rest in the figure's font.
    bottom.set_title(r"Coefficient $\lambda_{m}$ of the last error's standardized affinity, with student intercepts",
                     math_fontfamily="stix")
    bottom.legend(loc="upper center", ncol=4, frameon=False)
    for ax in (top, bottom):
        ax.grid(axis="y", **GRID)
        ax.set_axisbelow(True)
    fig.tight_layout(h_pad=1.2)
    renderer, pad = fig.canvas.get_renderer(), 0.1   # the padding savefig puts around a tight crop
    boxes = [ax.get_tightbbox(renderer).transformed(fig.dpi_scale_trans.inverted()) for ax in (top, bottom)]
    left, right = min(b.x0 for b in boxes) - pad, max(b.x1 for b in boxes) + pad
    # A crop only moves the page edges: the panel outside it would still be written into the PDF, where
    # text search and screen readers find it. Hiding it leaves it out of the file.
    for name, other, box in zip(["prediction", "coefficients"], (bottom, top), boxes):
        other.set_visible(False)
        save(fig, out, name, matplotlib.transforms.Bbox.from_extents(left, box.y0 - pad, right, box.y1 + pad))
        other.set_visible(True)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS)
    p.add_argument("--run", default="flash-3_8-blind-session8-v2", help="the prediction.py run")
    p.add_argument("--retention", default="retention-flash-3_8-blind-v2", help="the retention.py run")
    p.add_argument("--out", type=Path, default=Path("figures/part3"))
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    run, retention = args.root / "part3" / args.run, args.root / "part3" / args.retention
    prediction_figure(pd.read_csv(run / "metrics.csv"), pd.read_csv(run / "terms.csv"),
                      pd.read_csv(retention / "terms.csv"), args.out)


if __name__ == "__main__":
    main()
