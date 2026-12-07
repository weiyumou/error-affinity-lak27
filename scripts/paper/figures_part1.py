"""The paper's Part 1 figures, the category distributions, the AUC figure and the split-half
reliability of a question's errors, drawn from the saved Part 1 results into the figures
directory.

Every figure reads the CSVs a Part 1 script wrote (all the data, one label set) and never
recomputes a statistic, so a figure can only show what a report
already says. The one exception is the category-distribution figure, which needs the
transaction rows themselves and rebuilds them through ``validity.build`` exactly as the
report did.

Usage:
    python scripts/paper/figures_part1.py [results] [--labels DIR] [--out figures/part1]
        [--only auc categories reliability]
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
sys.path.insert(0, str(Path(__file__).parents[1] / "eval" / "part1"))
import build_frames as frame
from classify_responses import LABELS_HELP, load_labels
from validity import MEASURES, build

FORMAT_COLORS = {"Fill in Blank": "#2a78d6", "Short Answer": "#eb6834"}   # the two series of the AUC figure
# The short-answer bars are also outlined and hatched in a darker shade, so the formats stay apart in greyscale.
FORMAT_HATCH = {"Fill in Blank": (None, "white"), "Short Answer": ("////", "#9a3c12")}
FORMATS = {"Fill in Blank": "FIB", "Short Answer": "SHA"}
# The reliability figure's two series, apart from the format colours of the AUC figure beside it.
HALVES_COLOR, CROSS_COLOR, BASELINE_COLOR = "#34588c", "#9fb8d9", "0.6"
CATEGORIES = ["accepted_exact", "accepted_paraphrase", "substantive_error", "explicit_nonanswer", "uninterpretable"]
# The unit each measure is drawn in; the closeness judges are log-odds of their True reply.
UNITS = {"Phi-4 PMI": "nats per token", "Phi-4 closeness": "log-odds", "Jev closeness": "log-odds"}
CATEGORY_NAMES = {"accepted_exact": "accepted\nexact", "accepted_paraphrase": "accepted\nparaphrase",   # tick labels, broken
                  "substantive_error": "substantive\nerror", "explicit_nonanswer": "explicit\nnon-answer",   # by hand so no two
                  "uninterpretable": "uninter-\npretable"}                                                     # collide
GRID = {"color": "0.85", "lw": 0.6}

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "0.4", "axes.linewidth": 0.6, "pdf.fonttype": 42})


# Only the PDF goes into the paper's figures directory; a PNG for checking the layout by
# eye goes to a scratch directory, so the figures directory carries one file per figure.
PREVIEW = Path(tempfile.gettempdir()) / "error-affinity-figures" / "part1"


def save(fig, out: Path, name: str):
    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(PREVIEW / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.pdf (preview {PREVIEW / name}.png)")


def format_legend(fig, handles, left, right, y: float, shift: float = 0.08):
    """The FIB and SHA legend items either side of the middle of the gutter between the left and
    right columns of panels (the right column's edge is its tick labels, not its spine), the SHA
    one ``shift`` inches further out. Call it once the layout is final."""
    renderer, to_fig = fig.canvas.get_renderer(), fig.transFigure.inverted()
    mid = (max(ax.get_tightbbox(renderer).transformed(to_fig).x1 for ax in left)
           + min(ax.get_tightbbox(renderer).transformed(to_fig).x0 for ax in right)) / 2
    for handle, loc, dx in zip(handles, ["lower right", "lower left"], [0, shift / fig.get_figwidth()]):
        fig.legend(handles=[handle], loc=loc, frameon=False, bbox_to_anchor=(mid + dx, y))


def categories_figure(ev: pd.DataFrame, out: Path):
    """Score distribution of each response category, one panel per measure in a 3 x 2 grid, with
    the FIB and SHA boxes side by side. The figure has no colour: the panel title names the measure,
    the SHA boxes are hatched and the medians are black."""
    fig, axes = plt.subplots(3, 2, figsize=(6.6, 3.7), sharex=True)
    x = np.arange(len(CATEGORIES))
    width = 0.38
    face = {f: "white" if FORMAT_HATCH[f][0] else "0.9" for f in FORMATS}
    for ax, (label, col) in zip(axes.flat, MEASURES.items()):
        for j, fmt in enumerate(FORMATS):
            sub = ev[ev.free_text & (ev.type == fmt) & ev[col].notna()]
            data = [sub.loc[sub.category == c, col].to_numpy() for c in CATEGORIES]
            ax.boxplot(data, positions=x + (j - 0.5) * (width + 0.03), widths=width, patch_artist=True,
                       showfliers=False, boxprops={"facecolor": face[fmt], "edgecolor": "0.35", "lw": 0.7,
                                                   "hatch": FORMAT_HATCH[fmt][0]},
                       whiskerprops={"color": "0.35", "lw": 0.7}, capprops={"color": "0.35", "lw": 0.7},
                       medianprops={"color": "black", "lw": 1.6})
        ax.set_xticks(x)
        ax.set_xticklabels([CATEGORY_NAMES[c] for c in CATEGORIES])
        ax.set_xlim(-0.6, len(CATEGORIES) - 0.4)
        if label in UNITS:
            ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
        else:   # the three similarities, at most 1
            ax.set_yticks([0, 0.5, 1])
        ax.grid(axis="y", **GRID)
        ax.set_axisbelow(True)
        ax.set_title(label + (f" ({UNITS[label]})" if label in UNITS else ""))
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.5, w_pad=1.2)
    handles = [matplotlib.patches.Patch(facecolor=face[f], edgecolor="0.35", hatch=FORMAT_HATCH[f][0], lw=0.7,
                                        label=f"{f} ({s})") for f, s in FORMATS.items()]
    format_legend(fig, handles, axes[:, 0], axes[:, 1], -0.01)
    save(fig, out, "categories")


def auc_figure(auc: pd.DataFrame, out: Path):
    """Within-question AUC on the two category contrasts, one panel each: the six measures along
    the horizontal axis, a bar per format rising from chance (.5), and the question-group bootstrap
    interval. A bar below .5 means the measure ranks the contrast backwards. The short-answer bars
    are hatched as well as coloured."""
    contrasts = [("accepted paraphrase vs substantive incorrect", "Accepted paraphrase over substantive error"),
                 ("substantive incorrect vs explicit non-answer", "Substantive error over explicit non-answer")]
    labels = list(MEASURES)
    x = np.arange(len(labels))
    width = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.7))
    for ax, (key, title) in zip(axes, contrasts):
        for j, fmt in enumerate(FORMATS):
            t = auc[(auc.contrast == key) & (auc.type == fmt)].set_index("measure").loc[labels]
            pos = x + (j - 0.5) * (width + 0.04)
            hatch, edge = FORMAT_HATCH[fmt]
            ax.bar(pos, t.within - 0.5, width, bottom=0.5, color=FORMAT_COLORS[fmt], edgecolor=edge,
                   lw=0.7 if hatch else 0.6, hatch=hatch, label=f"{fmt} ({FORMATS[fmt]})")
            ax.errorbar(pos, t.within, yerr=[t.within - t.within_low, t.within_high - t.within], fmt="none",
                        ecolor="0.25", elinewidth=0.8, capsize=1.6)
        ax.axhline(0.5, color="0.35", lw=0.8)
        low = min(0.5, float(auc[auc.contrast == key].within_low.min()) - 0.05)
        ax.set_ylim(np.floor(low * 10) / 10, 1.0)
        ax.set_xticks(x)
        ax.set_xticklabels([m.replace(" ", "\n", 1) for m in labels], fontsize=6.3)   # break at the space, never inside a word
        ax.margins(x=0.02)
        ax.grid(axis="y", **GRID)
        ax.set_axisbelow(True)
        ax.set_title(title)
    axes[0].set_ylabel("Within-question AUC")
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=1.0)
    format_legend(fig, axes[0].get_legend_handles_labels()[0], axes[:1], axes[1:], -0.02)
    save(fig, out, "auc")


def reliability_figure(rel: pd.DataFrame, out: Path, support: int = 5):
    """Split-half reliability of the questions, over random halves of the students: the correctness
    rate as the baseline, then per measure the mean error affinity of one half against the other and
    against the other half's correctness rate, over the questions with at least ``support`` erring
    students in both halves. Whiskers are the 2.5 to 97.5% range over the splits. The two series
    differ in pattern as well as shade (the light bars are outlined and hatched), so they stay
    apart in greyscale."""
    rel = rel[rel.level.eq("question") & rel.support.eq(support)].set_index("statistic")
    labels = list(MEASURES)
    width, gap = 0.36, 0.04
    x = 1.5 + np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.0, 2.6))

    def bars(pos, value, low, high, color, label=None, signed=False, hatch=None):
        pos, value, low, high = (np.atleast_1d(np.asarray(v, float)) for v in (pos, value, low, high))
        ax.bar(pos, value, width, color=color, edgecolor=HALVES_COLOR if hatch else "white", lw=0.7 if hatch else 0.6,
               hatch=hatch, label=label)
        ax.errorbar(pos, value, yerr=[value - low, high - value], fmt="none", ecolor="0.25", elinewidth=0.8, capsize=1.6)
        for p, v, lo, hi in zip(pos, value, low, high):
            text = (f"{v:+.2f}" if signed else f"{v:.2f}").replace("-", "\u2212")
            ax.text(p, hi + 0.02 if v >= 0 else lo - 0.02, text, ha="center", va="bottom" if v >= 0 else "top",
                    fontsize=5.8, color="0.2")

    c = rel.loc["correctness rate"]
    bars(0.0, c.r, c.r_low, c.r_high, BASELINE_COLOR)
    ax.axvline((0.0 + x[0] - (width + gap) / 2) / 2, color="0.45", lw=0.8, ls="--")   # halfway between the bars beside it
    m = rel.loc[[f"{k}: mean error score" for k in labels]]
    bars(x - (width + gap) / 2, m.r, m.r_low, m.r_high, HALVES_COLOR, "Mean error affinity, one half against the other")
    bars(x + (width + gap) / 2, m.r_with_correctness, m.r_with_correctness_low, m.r_with_correctness_high, CROSS_COLOR,
         "Mean error affinity against the other half's correctness rate", signed=True, hatch="////")
    ax.axhline(0, color="0.35", lw=0.8)
    ax.set_xticks([0.0, *x])
    ax.set_xticklabels(["Correctness\nrate", *(k.replace(" ", "\n", 1) for k in labels)], fontsize=6.8)
    ax.set_xlim(-0.55, x[-1] + 0.55)
    ax.set_ylim(-0.25, 1.0)
    ax.set_ylabel("Correlation between halves")
    ax.set_title("Split-half reliability of a question's correctness rate and mean error affinity")
    ax.grid(axis="y", **GRID)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, out, "reliability")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS)
    p.add_argument("--labels", type=Path, help=LABELS_HELP)
    p.add_argument("--out", type=Path, default=Path("figures/part1"))
    p.add_argument("--only", nargs="+", choices=["auc", "categories", "reliability"],
                   help="draw only these figures")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    label_set = load_labels(args.root, args.labels)[1]["set"]
    run = frame.part1_dir(args.root, label_set)
    draw = set(args.only or ["auc", "categories", "reliability"])

    if "auc" in draw:
        auc_figure(pd.read_csv(run / "validity" / "agreement.csv"), args.out)
    if "reliability" in draw:
        reliability_figure(pd.read_csv(run / "profiles" / "reliability.csv"), args.out)
    if "categories" in draw:
        ev, _, _ = build(args.root, args.labels)
        categories_figure(ev, args.out)


if __name__ == "__main__":
    main()
