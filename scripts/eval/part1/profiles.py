"""Part 1: how much of a score belongs to the question, and how much to the student.

Three analyses of the substantive errors, the six measures on the same rows:

1. **The question's share.** How much of each measure's variance among errors lies between
   questions, and how much of that the question sets with no student involved: the score the
   measure gives the question's MCQ distractors against the same key (strings nobody typed) and
   the length of its accepted answers. A long key lowers every similarity to it, whatever the
   error said.
2. **Question profiles.** Split-half reliability in the sense of Effenberger and Pelánek
   (2021): split the students into two halves at random, estimate each item's correctness rate
   and mean error score in each half, and correlate the two halves over items; also with the
   correctness rate and the mean error length taken out within the half, and with the
   distractor level taken out as well. Repeated over random splits and reported by the support
   required in both halves, because a question with three errors in each half cannot be
   reliable. Items are questions, question groups (one fact in its formats) and topics.
3. **Student profiles.** The same idea turned around: deal the standards into two halves at
   random and correlate, over students, the mean within-question z-score of their errors in the
   two halves, beside the same for their correctness rate. The z-score is what Parts 2 and 3
   model, so this says whether the standing of a student's errors among their questions' errors
   is a property of the student, and the cross correlation with the other half's correctness
   rate says how much of it is ability.

Labels are chosen as in ``validity.py``.

Usage:
    python scripts/eval/part1/profiles.py [results] [--labels DIR] [--splits 50]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "prepare"))   # scripts/prepare/: the frame and the labels
sys.path.insert(0, str(Path(__file__).parent))                   # scripts/eval/part1/: the loader
sys.path.insert(0, str(Path(__file__).parents[1] / "shared"))   # scripts/eval/shared/: the scores and the z-score
import build_frames as frame
from classify_responses import LABELS_HELP
from observations import load_scores, within_question_z
from validity import MEASURES, STANDARD, STUDENT, build

LEVELS = {"question": "qid", "question group": "qgroup", "topic": STANDARD}
SUPPORT = [3, 5, 10, 20]            # erring students an item needs in both halves
STUDENT_SUPPORT = [5, 10, 20]       # errors a student needs in both halves
KINDS = {"mean error score": "", "residual on correctness and length": " residual",
         "residual on correctness, length and distractor level": " distractor residual"}
KEY = {"distractor level": ["level"], "key length": ["key_length"], "both": ["level", "key_length"]}


def distractor_levels(root: Path) -> pd.DataFrame:
    """Per question, each measure's mean over its scored distractors: the level the key gives
    a wrong answer, with no student involved. Questions without distractors are absent."""
    d = load_scores(root, roles=("distractor",))
    return d.groupby("qid")[list(MEASURES.values())].mean().rename(columns={c: f"{n} distractors" for n, c in MEASURES.items()})


def question_share(err: pd.DataFrame, levels: pd.DataFrame, questions: dict, n_boot: int, seed: int) -> pd.DataFrame:
    """The share of each measure's variance among errors that lies between questions, and the share
    of that between-question variance the question's own properties explain.

    Transactions weighted: the between share is the variance of the rows' question means over the
    variance of the rows. The explained share is the R^2 of the question means, weighted by their
    errors, on the question's distractor level for the measure, on the log mean length of its
    accepted answers, and on both. Intervals resample question groups.
    """
    q, qids = pd.factorize(err.qid)
    groups, g = np.unique(err.qgroup.to_numpy(), return_inverse=True)
    nq = len(qids)
    key_length = np.log([np.mean([len(a) for a in questions[x]["references"]]) for x in qids])
    rng = np.random.default_rng(seed)
    draws = [np.ones(len(groups))] + [np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))
                                      .astype(float) for _ in range(n_boot)]
    rows = []
    for name, c in MEASURES.items():
        v = err[c].to_numpy(float)
        features = {"level": levels[f"{name} distractors"].reindex(qids).to_numpy(), "key_length": key_length}
        out = np.empty((len(draws), 1 + len(KEY)))
        for b, wg in enumerate(draws):
            w, wq = wg[g], np.bincount(q, wg[g], nq)
            m = np.bincount(q, w * v, nq) / np.maximum(wq, 1e-12)
            grand = (w * v).sum() / w.sum()
            out[b, 0] = (wq * (m - grand) ** 2).sum() / (w * (v - grand) ** 2).sum()
            for k, cols in enumerate(KEY.values(), start=1):
                ok = (wq > 0) & np.all([np.isfinite(features[f]) for f in cols], axis=0)
                x = np.column_stack([np.ones(ok.sum()), *[features[f][ok] for f in cols]])
                root_w = np.sqrt(wq[ok])
                beta = np.linalg.lstsq(x * root_w[:, None], m[ok] * root_w, rcond=None)[0]
                centred = m[ok] - np.average(m[ok], weights=wq[ok])
                out[b, k] = 1 - (wq[ok] * (m[ok] - x @ beta) ** 2).sum() / (wq[ok] * centred ** 2).sum()
        row = {"measure": name, "errors": len(err), "questions": nq}
        for k, stat in enumerate(["between questions", *[f"explained by {f}" for f in KEY]]):
            row[stat] = round(out[0, k], 4)
            row[f"{stat} low"], row[f"{stat} high"] = np.percentile(out[1:, k], [2.5, 97.5]).round(4)
        rows.append(row)
    return pd.DataFrame(rows)


def half_statistics(free: pd.DataFrame, level: str) -> pd.DataFrame:
    """Per item and half: correctness rate, support, and each measure's mean error score, raw
    and residualized within the half on correctness rate and mean error length, and again
    with the item's distractor level (error-weighted over its questions) as a third regressor,
    over the items whose questions have distractors."""
    err = free[free.category.eq("substantive_error")]
    stats = free.groupby([level, "half"]).agg(correct=("correct", "mean"), responses=("correct", "size"))
    e = err.groupby([level, "half"]).agg(support=(STUDENT, "nunique"), length=("text", lambda s: s.str.len().mean()),
                                         **{name: (col, "mean") for name, col in MEASURES.items()},
                                         **{f"{name} distractors": (f"{name} distractors", "mean") for name in MEASURES})
    stats = stats.join(e).reset_index()
    stats = stats[stats.support.notna()]
    for _, d in stats.groupby("half"):
        x = np.column_stack([np.ones(len(d)), d.correct, d.length])
        for name in MEASURES:
            y = d[name].to_numpy(float)
            beta = np.linalg.lstsq(x, y, rcond=None)[0]
            stats.loc[d.index, f"{name} residual"] = y - x @ beta
            lvl = d[f"{name} distractors"].to_numpy(float)
            ok = np.isfinite(lvl)
            xd = np.column_stack([x[ok], lvl[ok]])
            beta = np.linalg.lstsq(xd, y[ok], rcond=None)[0]
            stats.loc[d.index[ok], f"{name} distractor residual"] = y[ok] - xd @ beta
    return stats


def question_reliability(free: pd.DataFrame, level: str, splits: int, seed: int) -> pd.DataFrame:
    """Split-half correlations of item statistics over random student halves, by minimum support in both halves."""
    students = free[STUDENT].unique()
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(splits):
        half = pd.Series(rng.permutation(len(students)) % 2, index=students)
        f = free.assign(half=free[STUDENT].map(half).to_numpy())
        stats = half_statistics(f, level)
        a, b = [stats[stats.half.eq(h)].set_index(level) for h in (0, 1)]
        both = a.index.intersection(b.index)
        a, b = a.loc[both], b.loc[both]
        for k in SUPPORT:
            keep = a.support.ge(k) & b.support.ge(k)
            if keep.sum() < 10:
                continue
            x, y = a[keep], b[keep]
            rows.append({"split": s, "support": k, "items": int(keep.sum()), "statistic": "correctness rate",
                         "r": np.corrcoef(x.correct, y.correct)[0, 1], "r_with_correctness": np.nan,
                         "r_with_distractors": np.nan})
            for name in MEASURES:
                lvl = x[f"{name} distractors"]
                for kind, suffix in KINDS.items():
                    col = name + suffix
                    # the distractor residual exists only where the question has distractors
                    ok = x[col].notna() & y[col].notna()
                    if ok.sum() < 10:
                        continue
                    rows.append({"split": s, "support": k, "items": int(ok.sum()), "statistic": f"{name}: {kind}",
                                 "r": np.corrcoef(x[col][ok], y[col][ok])[0, 1],
                                 "r_with_correctness": np.corrcoef(x[col][ok], y.correct[ok])[0, 1],
                                 "r_with_distractors": np.corrcoef(x[col][ok], lvl[ok])[0, 1]})
    r = pd.DataFrame(rows)
    out = r.groupby(["support", "statistic"], sort=False).agg(
        items=("items", "mean"), r=("r", "mean"), r_low=("r", lambda v: v.quantile(.025)),
        r_high=("r", lambda v: v.quantile(.975)), r_with_correctness=("r_with_correctness", "mean"),
        r_with_correctness_low=("r_with_correctness", lambda v: v.quantile(.025)),
        r_with_correctness_high=("r_with_correctness", lambda v: v.quantile(.975)),
        r_with_distractors=("r_with_distractors", "mean")).reset_index()
    out["spearman_brown"] = 2 * out.r / (1 + out.r)
    return out


def student_reliability(err: pd.DataFrame, free: pd.DataFrame, splits: int, seed: int) -> pd.DataFrame:
    """Split-half reliability of a student's mean error z-score, beside that of their correctness rate.

    ``err`` carries each measure's within-question z-score (``z <measure>``). Each split deals
    every standard into one of two halves at random; per student and half, the mean z-score of
    their errors and the correctness rate of their non-blank free-text responses. The halves are
    correlated over the students with at least the required number of errors in both, and
    ``r_with_correctness`` correlates one half's mean z-score with the other half's correctness
    rate.
    """
    topics = err[STANDARD].unique()
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(splits):
        half = pd.Series(rng.permutation(len(topics)) % 2, index=topics)
        e = err.assign(half=err[STANDARD].map(half).to_numpy())
        f = free.assign(half=free[STANDARD].map(half).to_numpy())
        means = e.groupby([STUDENT, "half"]).agg(n=("qid", "size"), **{n: (f"z {n}", "mean") for n in MEASURES}).unstack("half")
        correct = f.groupby([STUDENT, "half"]).correct.mean().unstack("half").reindex(means.index)
        for k in STUDENT_SUPPORT:
            keep = means["n"].ge(k).all(axis=1)
            m, c = means[keep], correct[keep]
            rows.append({"split": s, "min_errors": k, "students": int(keep.sum()), "statistic": "correctness rate",
                         "r": c[0].corr(c[1]), "r_with_correctness": np.nan})
            for n in MEASURES:
                rows.append({"split": s, "min_errors": k, "students": int(keep.sum()), "statistic": n,
                             "r": m[n][0].corr(m[n][1]), "r_with_correctness": m[n][0].corr(c[1])})
    r = pd.DataFrame(rows)
    out = r.groupby(["min_errors", "statistic"], sort=False).agg(
        students=("students", "mean"), r=("r", "mean"), r_low=("r", lambda v: v.quantile(.025)),
        r_high=("r", lambda v: v.quantile(.975)), r_with_correctness=("r_with_correctness", "mean"),
        r_with_correctness_low=("r_with_correctness", lambda v: v.quantile(.025)),
        r_with_correctness_high=("r_with_correctness", lambda v: v.quantile(.975))).reset_index()
    out["spearman_brown"] = 2 * out.r / (1 + out.r)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS)
    p.add_argument("--out", type=Path, help="default <root>/part1[/labels-<set>]/profiles")
    p.add_argument("--labels", type=Path, help=LABELS_HELP)
    p.add_argument("--splits", type=int, default=50)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    ev, questions, meta = build(args.root, args.labels)
    out = args.out or frame.part1_dir(args.root, meta["set"], "profiles")
    out.mkdir(parents=True, exist_ok=True)
    complete = ev[list(MEASURES.values())].notna().all(axis=1)
    free = ev[ev.free_text & ev.text.ne("") & (complete | ev.category.ne("substantive_error"))].copy()
    levels = distractor_levels(args.root)
    free = free.join(levels, on="qid")
    err = free[free.category.eq("substantive_error")].copy()
    with_distractors = err.qid.isin(levels.index)
    z = within_question_z(err[list(MEASURES.values())], err.qid, np.ones(len(err), bool))
    for n, c in MEASURES.items():
        err[f"z {n}"] = z[c]

    share = question_share(err, levels, questions, args.n_boot, args.seed)
    share.to_csv(out / "variance.csv", index=False)
    tables = {name: question_reliability(free, level, args.splits, args.seed).assign(level=name)
              for name, level in LEVELS.items()}
    table = pd.concat(tables.values())
    table.to_csv(out / "reliability.csv", index=False)
    scored = err[z.notna().all(axis=1)]
    students = student_reliability(scored, free, args.splits, args.seed)
    students.to_csv(out / "students.csv", index=False)

    def ci(v, lo, hi):
        return [f"{a:.3f} [{b:.3f}, {c:.3f}]" for a, b, c in zip(v, lo, hi)]

    lines = [f"# Part 1: how much of a score belongs to the question, and how much to the student ({out})", "",
             f"{len(free)} non-blank free-text transactions on {free.qid.nunique()} questions, labels "
             f"`{meta['classifier']}`, {free[STUDENT].nunique()} students; {len(err)} substantive errors scored by "
             f"all six measures, {with_distractors.mean():.0%} of them on questions with scored MCQ distractors.", "",
             "## 1. The question's share", "",
             "The share of each measure's variance among substantive errors that lies between the questions' "
             "mean error scores, transactions weighted, and the share of that between-question variance "
             "explained by two properties of the question alone, weighted by its errors: its distractor level "
             "(the measure's mean over the question's MCQ distractors, scored against the same key, strings "
             "no student typed) and the log mean length of its accepted answers. Intervals resample question "
             "groups.", "",
             pd.DataFrame({"measure": share.measure,
                           **{stat: ci(share[stat], share[f"{stat} low"], share[f"{stat} high"])
                              for stat in ["between questions", *[f"explained by {f}" for f in KEY]]}})
             .to_markdown(index=False), "",
             "## 2. Question profiles", "",
             f"{args.splits} random splits of the students into halves; `r` is the mean correlation across halves "
             "over splits with its 2.5 to 97.5% range, `items` the mean number of items with at least the required "
             "number of erring students in both halves, `r with correctness` the correlation of the statistic in "
             "one half with the correctness rate in the other (its range over splits is in the CSV), "
             "`r with distractors` its correlation with the "
             "item's distractor level, and Spearman-Brown the reliability the full sample implies. The residual "
             "rows take out, within the half, the item's correctness rate and mean error length, and then its "
             "distractor level as well.", ""]
    for name in LEVELS:
        t = tables[name]
        lines += [f"### {name}s", ""]
        for k in SUPPORT:
            s = t[t.support.eq(k)]
            if s.empty:
                continue
            show = pd.DataFrame({"statistic": s.statistic, "items": s["items"].round(0).astype(int),
                                 "r [range over splits]": ci(s.r, s.r_low, s.r_high),
                                 "Spearman-Brown": s.spearman_brown.round(3),
                                 "r with correctness": s.r_with_correctness.round(3),
                                 "r with distractors": s.r_with_distractors.round(3)})
            lines += [f"**at least {k} erring students per half**", "", show.to_markdown(index=False), ""]
    lines += ["The correctness-rate row is what a reproducible item property looks like at this support. A mean "
              "error score that approaches it is a property of the question; the part that sits on the "
              "distractor level is the key rather than the students.", "",
              "## 3. Student profiles", "",
              f"{args.splits} random splits of the standards into halves. Per student and half: the mean "
              "within-question z-score of their substantive errors (`within_question_z` over all of them, on the "
              f"{len(scored)} errors whose six z-scores are defined) and the correctness rate of their non-blank "
              "free-text responses. `r` is the mean correlation of the two halves over students with at least the "
              "required number of errors in both, with its range over splits; `r with correctness` correlates one "
              "half's mean z-score with the other half's correctness rate.", ""]
    for k in STUDENT_SUPPORT:
        s = students[students.min_errors.eq(k)]
        show = pd.DataFrame({"statistic": s.statistic, "students": s.students.round(0).astype(int),
                             "r [range over splits]": ci(s.r, s.r_low, s.r_high),
                             "Spearman-Brown": s.spearman_brown.round(3),
                             "r with correctness": s.r_with_correctness.round(3)})
        lines += [f"**at least {k} errors per half**", "", show.to_markdown(index=False), ""]
    lines += ["A student's correctness rate draws on every response and the mean z-score only on their errors, "
              "so the two reliabilities rest on different amounts of evidence at the same threshold.", ""]
    text = "\n".join(lines)
    (out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
