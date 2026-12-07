"""Key-swap test of why Phi-4 closeness ranks explicit non-answers above substantive errors.

Phi-4 is asked whether the student's answer is close to the accepted answer it is shown. A
non-answer makes no claim, so the judgement on it has nothing to weigh but the answer it was
shown; a substantive error contradicts that answer and is judged far from it whichever answer
that is. If that is why non-answers score above errors, showing a distractor in the accepted
answer's slot should lower non-answer scores much more than error scores, and the ordering
of the two classes should close or reverse.

``score_lm.py close --swap`` judged every response against each of its question's
distractors with the paper's prompt. The swapped score is the paper's reduction taken over
the distractors instead of the accepted answers, log-mean-exp of the log-odds, so both
conditions are on the log-odds scale the measure is read on. A distractor
equal to the response is left out, so an error is never judged against its own text. The
``key`` condition is the measure itself, read from ``close.parquet``.

Categories come from ``validity.build`` over every free-text response, so the rows are the
transactions Part 1 reports on.

Usage:
    python scripts/eval/part1/key_swap.py [results] [--labels DIR]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

sys.path.insert(0, str(Path(__file__).parents[2] / "prepare"))   # scripts/prepare/: the frame and the labels
sys.path.insert(0, str(Path(__file__).parent))                   # the Part 1 loader and the AUC table
import build_frames as frame
from classify_responses import LABELS_HELP
from validity import MEASURES, auc_table, build

MEASURE = "Phi-4 closeness"
SWAP = "phi-4/close_swap.parquet"
CONDITIONS = ["key", "swap"]
CLASSES = ["accepted_exact", "accepted_paraphrase", "substantive_error", "explicit_nonanswer", "uninterpretable"]


def swapped_scores(root: Path) -> pd.DataFrame:
    """Per response string, closeness reduced over the question's distractors other than the
    response itself, as log-odds, and how many distractors that reduction used."""
    qs, _ = frame.load(root)
    p = pd.read_parquet(root / frame.SCORES / SWAP)
    j = p.slot.str.removeprefix("dis:").astype(int)
    shown = pd.Series([qs[q]["distractors"][i] for q, i in zip(p.qid, j)], index=p.index)
    p = p[shown.map(frame.normalize).ne(p.text.map(frame.normalize))]
    g = p.groupby(["qid", "text"])["s"]
    return pd.DataFrame({"swap": g.agg(lambda s: logsumexp(s) - np.log(len(s))),
                         "n_swap": g.size()}).reset_index()


def class_means(d: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    """Transaction-weighted mean closeness per category under each condition, the drop the swap
    causes, and the non-answer drop minus the error drop, with question-group intervals."""
    rng = np.random.default_rng(seed)
    ug, ginv = np.unique(d.qgroup.to_numpy(), return_inverse=True)
    cat = d.category.to_numpy()
    vals = {c: d[c].to_numpy(dtype=float) for c in (*CONDITIONS, "drop")}

    def stats(wg: np.ndarray) -> dict:
        w = wg[ginv]
        out = {}
        for k in CLASSES:
            for c, v in vals.items():
                ok = (cat == k) & (w > 0) & ~np.isnan(v)
                out[k, c] = float(np.average(v[ok], weights=w[ok])) if ok.any() else np.nan
        out["gap", "drop"] = out["explicit_nonanswer", "drop"] - out["substantive_error", "drop"]
        return out

    point = stats(np.ones(len(ug)))
    boots = [stats(np.bincount(rng.integers(0, len(ug), len(ug)), minlength=len(ug)).astype(float))
             for _ in range(n_boot)]
    rows = []
    for k in (*CLASSES, "gap"):
        b = np.array([bt[k, "drop"] for bt in boots])
        row = {"category": k if k != "gap" else "non-answer drop minus error drop",
               "n": int((cat == k).sum()) if k != "gap" else np.nan}
        for c in CONDITIONS:
            row[c] = round(point[k, c], 3) if k != "gap" else np.nan
        row |= {"drop": round(point[k, "drop"], 3), "drop_low": round(np.percentile(b, 2.5), 3),
                "drop_high": round(np.percentile(b, 97.5), 3)}
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS)
    p.add_argument("--out", type=Path, help="where the report goes; default <root>/part1[/labels-<set>]/key_swap")
    p.add_argument("--labels", type=Path, help=LABELS_HELP)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    ev, _, meta = build(args.root, args.labels)
    out = args.out or frame.part1_dir(args.root, meta["set"], "key_swap")
    out.mkdir(parents=True, exist_ok=True)

    ev = ev[ev.free_text & ev.category.isin(CLASSES)].merge(swapped_scores(args.root), on=["qid", "text"], how="left")
    ev["key"] = ev[MEASURES[MEASURE]]
    n_all = len(ev)
    ev = ev[ev.key.notna() & ev.swap.notna()].copy()
    ev["drop"] = ev.key - ev.swap

    cat = ev.category.to_numpy()
    means, aucs = [], []
    for t in (*frame.FREE_TEXT, "free text"):
        sub = np.ones(len(ev), dtype=bool) if t == "free text" else (ev.type == t).to_numpy()
        means.append(class_means(ev[sub], args.n_boot, args.seed).assign(type=t))
        tab = auc_table(ev, {c: c for c in CONDITIONS}, sub & (cat == "substantive_error"),
                        sub & (cat == "explicit_nonanswer"), args.n_boot, args.seed, baseline=None)
        aucs.append(tab.assign(type=t))
    means, aucs = pd.concat(means), pd.concat(aucs)
    means.to_csv(out / "means.csv", index=False)
    aucs.to_csv(out / "auc.csv", index=False)

    err, gu = means[means.type.eq("free text")].set_index("category").loc[["substantive_error", "explicit_nonanswer"]].itertuples()
    lines = [f"# Key-swap test of Phi-4 closeness ({out})", "",
             f"{len(ev)} free-text transactions on {ev.qid.nunique()} questions, "
             f"labels `{meta['classifier']}`; {n_all - len(ev)} rows had no accepted-answer or no "
             "distractor score (a question without distractors, or an error equal to its only distractor). "
             f"Responses are judged against a median of {int(ev.n_swap.median())} distractors.", "",
             "`key` is the paper's Phi-4 closeness: log-mean-exp of the True/False log-odds over the "
             "accepted answers. `swap` is the same reduction over the question's "
             "distractors, leaving out any distractor equal to the response. `drop` is `key` minus "
             "`swap`, transaction weighted; intervals resample question groups.", "",
             "## Mean closeness by category and condition", "",
             means[["type", *means.columns.drop("type")]].to_markdown(index=False), "",
             f"Over both formats, swapping the key lowers explicit non-answers by {gu.drop:.3f} "
             f"[{gu.drop_low:.3f}, {gu.drop_high:.3f}] and substantive errors by {err.drop:.3f} "
             f"[{err.drop_low:.3f}, {err.drop_high:.3f}].", "",
             "## Substantive error over explicit non-answer, within-question AUC", "",
             "Above .5 ranks the attempted answer higher. The paper's reversal is the `key` row; the "
             "test is whether it survives when the answer shown is wrong.", ""]
    for t, g in aucs.groupby("type", sort=False):
        shown = pd.DataFrame({"condition": g.measure, **{kind: [f"{v:.3f} [{lo:.3f}, {hi:.3f}]" for v, lo, hi in
                                                                zip(g[kind], g[f"{kind}_low"], g[f"{kind}_high"])]
                                                         for kind in ("within", "pooled")}})
        lines += [f"**{t}** ({g.n_pos.iloc[0]} vs {g.n_neg.iloc[0]} rows, {g.questions.iloc[0]} questions with both)", "",
                  shown.to_markdown(index=False), ""]
    text = "\n".join(lines)
    (out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
