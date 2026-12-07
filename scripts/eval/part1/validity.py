"""Part 1: what the measures capture, on every free-text response.

The response categories come from the platform's grade, a match against the accepted
answers, and the response-form labels. No quality score is read while they are assigned,
so the six measures are all judged against the same labels rather than against labels one
of them helped draw. Three kinds of evidence, in the order the paper reports them:

1. **Where each measure puts each category**: the score distributions, with inspected
   responses the measures rank against their category or against each other.
2. **Two category boundaries**, within-question AUC by format, also on length-matched pairs:
   accepted paraphrases over substantive errors, which is agreement with the grader where the
   text alone does not settle the grade, and substantive errors over explicit non-answers, an
   attempt over an abstention.
3. **How the measures order errors within a question**, the ordering Parts 2 and 3 model:
   the rank agreement between measures among substantive errors, and the criterion check,
   whether errors by students who do better on the course's other standards stand higher
   among their question's errors.

How much of a score belongs to the question or to the student is ``profiles.py``. Every AUC
here uses the rows all six measures score, so a difference between two measures is a
difference on the same responses. Intervals resample question groups, and for the criterion
question groups and students at once.

Usage:
    python scripts/eval/part1/validity.py [results] [--labels DIR] [--out DIR]
"""

import argparse
import sys
import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).parents[2] / "prepare"))   # scripts/prepare/: the frame and the labels
sys.path.insert(0, str(Path(__file__).parents[1] / "shared"))   # scripts/eval/shared/: the loader and the measures
import build_frames as frame
from classify_responses import CATEGORIES, LABELS_HELP, load_labels
from observations import MEASURES, load_observations, within_question_z

BASELINE = "SBERT cosine"    # the measure differences are reported against
SCORED = CATEGORIES[:-1]     # every category except blank, which has no text to score
FIGURE_CATEGORIES = CATEGORIES[:4]   # the four the report's figure compares; the rest are table-only
BOUNDARIES = {"accepted paraphrase vs substantive incorrect": ("accepted_paraphrase", "substantive_error"),
              "substantive incorrect vs explicit non-answer": ("substantive_error", "explicit_nonanswer")}
LEN_BIN = 5          # characters per bin of the length-matched AUC
AUC_KINDS = ("within", "length_matched", "length_change", "pooled")
STUDENT, STANDARD = "Anon Student Id", "CF (Topic Text)"
ABILITY_MIN = 20     # graded responses on the other standards a student needs for the criterion
STAGES = {"pre-test": ["pre-test"], "learning": ["learning"], "post-test": ["post-test", "post-post-test"]}
DEFINITIONS = [
    ("accepted_exact", "Graded correct; matches an accepted answer after whitespace and case normalization."),
    ("accepted_paraphrase", "Graded correct; matches no accepted answer: a tolerated misspelling or a paraphrase."),
    ("substantive_error", "Graded incorrect; the text proposes an answer to the question."),
    ("explicit_nonanswer", "Graded incorrect; the text says the writer does not know, cannot or will not answer, "
                           "and proposes nothing."),
    ("uninterpretable", "Graded incorrect; the text proposes no answer and states no inability: punctuation, "
                        "placeholders, off-task or unreadable text."),
    ("blank", "No text entered. Counted, never scored."),
]


def build(root: Path, labels: Path | None = None) -> tuple[pd.DataFrame, dict, dict]:
    """Every multiple-choice, fill-in and short-answer transaction, with a category and the six measures.

    One row per transaction, so the categories are weighted the way the paper's claims are.
    Blank responses stay in, counted and never scored; multiple-choice rows carry no
    category, since a chosen option has no response form to classify, but their grades
    count towards the criterion.
    """
    tx = load_observations(root, labels)
    questions = frame.load(root)[0]
    meta = load_labels(root, labels)[1]
    ev = tx[tx["CF (Question Type)"].isin(frame.FORMATS)].copy()
    ev["qgroup"] = ev["CF (Question Group)"]
    ev["type"] = ev["CF (Question Type)"]
    missing = [c for c in MEASURES.values() if c not in ev.columns]
    if missing:
        raise SystemExit(f"these measures have not been scored under {root}: {missing}")
    meta |= {"qgroups": ev.qgroup.nunique(), "rows": len(ev), "questions": ev.qid.nunique()}
    return ev, questions, meta


def auc_table(d: pd.DataFrame, columns: dict[str, str], pos, neg, n_boot: int, seed: int,
              common: bool = True, baseline: str | None = BASELINE) -> pd.DataFrame:
    """Per measure, the AUC of the ``pos`` rows over the ``neg`` rows, with question-group bootstrap
    intervals and, when ``baseline`` is one of ``columns``, the paired difference from it.

    ``within`` is each question's AUC over its own rows, transactions weighted, averaged over the
    questions holding both classes, each question counting once; it is the paper's number.
    ``length_matched`` counts only the pairs whose two responses fall in the same
    LEN_BIN-character length bin of their question, over the questions holding such a pair;
    ``length_change`` is it minus ``within`` on those same questions, and ``pair_share`` the share
    of the within-question pairs it keeps. ``pooled`` is one AUC over every row, which also rewards
    a measure for separating easy questions from hard ones. Ties count half.

    With ``common``, every measure is read on the rows all of them score; otherwise each on its own
    rows, and a measure missing a row of a question loses that question. ``coverage`` is the share
    of the contrast's rows a measure scores; ``columns`` maps a display name to a column.
    """
    rows = np.asarray(pos, bool) | np.asarray(neg, bool)
    d, y = d[rows], np.asarray(pos, bool)[rows].astype(float)
    coverage = d[list(columns.values())].notna().mean()
    if common:
        keep = d[list(columns.values())].notna().all(axis=1).to_numpy()
        d, y = d[keep], y[keep]
    q = pd.factorize(d.qid)[0]
    groups, g = np.unique(d.qgroup.to_numpy(), return_inverse=True)
    nq = q.max() + 1
    q_group = np.zeros(nq, int)
    q_group[q] = g
    cell, cells = pd.factorize(pd.MultiIndex.from_arrays([q, d.text.str.len().to_numpy() // LEN_BIN]))
    cell_q = cells.get_level_values(0).to_numpy()
    rng = np.random.default_rng(seed)
    draws = [np.ones(len(groups))] + [np.bincount(rng.integers(0, len(groups), len(groups)), minlength=len(groups))
                                      .astype(float) for _ in range(n_boot)]

    def mann_whitney(v, grp, n, ok):
        """Per group, over the rows in ``ok``: the U of pos over neg (ties count half) and its pairs."""
        r = pd.Series(v[ok]).groupby(grp[ok]).rank().to_numpy()
        npos = np.bincount(grp[ok], weights=y[ok], minlength=n)
        u = np.bincount(grp[ok], weights=y[ok] * r, minlength=n) - npos * (npos + 1) / 2
        return u, npos * (np.bincount(grp[ok], minlength=n) - npos)

    def mean(values, weights):
        m = ~np.isnan(values) & (weights > 0)
        return float(np.average(values[m], weights=weights[m])) if m.any() else np.nan

    stats, counts = {}, {}
    for name, c in columns.items():
        v = d[c].to_numpy(float)
        ok = ~np.isnan(v)
        broken = np.bincount(q[~ok], minlength=nq) > 0      # a question this measure misses a row of
        u, pairs = mann_whitney(v, q, nq, ok)
        auc_q = np.where((pairs > 0) & ~broken, u / np.maximum(pairs, 1), np.nan)
        uc, pc = mann_whitney(v, cell, len(cells), ok)
        ul, pl = np.bincount(cell_q, uc, nq), np.bincount(cell_q, pc, nq)
        auc_len = np.where((pl > 0) & ~broken, ul / np.maximum(pl, 1), np.nan)
        values, vinv = np.unique(v[ok], return_inverse=True)   # the pooled AUC, from counts per distinct value
        yo, go = y[ok], g[ok]
        out = np.full((len(draws), len(AUC_KINDS)), np.nan)
        for b, wg in enumerate(draws):
            wq, w = wg[q_group], wg[go]
            wpos = np.bincount(vinv, w * yo, len(values))
            wneg = np.bincount(vinv, w * (1 - yo), len(values))
            with np.errstate(invalid="ignore", divide="ignore"):   # a draw can miss a class in a small contrast
                pooled = (wpos * (np.cumsum(wneg) - wneg / 2)).sum() / (wpos.sum() * wneg.sum())
            matched = mean(auc_len, wq)
            out[b] = (mean(auc_q, wq), matched, matched - mean(np.where(np.isnan(auc_len), np.nan, auc_q), wq), pooled)
        stats[name] = out
        counts[name] = {"n_pos": int(yo.sum()), "n_neg": int(len(yo) - yo.sum()),
                        "questions": int((~np.isnan(auc_q)).sum()), "length_questions": int((~np.isnan(auc_len)).sum()),
                        "pair_share": round(float(pl[~np.isnan(auc_q)].sum() / pairs[~np.isnan(auc_q)].sum()), 3)}
    table = []
    for name, c in columns.items():
        row = {"measure": name, "coverage": round(float(coverage[c]), 4), **counts[name], "qgroups": len(groups)}
        for k, kind in enumerate(AUC_KINDS):
            row[kind] = round(stats[name][0, k], 3)
            row[f"{kind}_low"], row[f"{kind}_high"] = np.nanpercentile(stats[name][1:, k], [2.5, 97.5]).round(3)
        if baseline in columns:
            for k, kind in enumerate(AUC_KINDS):
                if kind != "length_change":
                    diff = stats[name][:, k] - stats[baseline][:, k]
                    row[f"{kind}_vs_{baseline}"] = round(diff[0], 3)
                    row[f"{kind}_vs_{baseline}_low"], row[f"{kind}_vs_{baseline}_high"] = \
                        np.nanpercentile(diff[1:], [2.5, 97.5]).round(3)
        table.append(row)
    return pd.DataFrame(table)


def show(tab: pd.DataFrame, kinds=("within",)) -> pd.DataFrame:
    """An AUC table as the report prints it: each estimate and its interval in one cell, and the
    difference from the baseline for the first kind."""
    out = pd.DataFrame({"measure": tab.measure, "coverage": tab.coverage.map("{:.1%}".format)})
    for kind in kinds:
        sign = "+" if kind == "length_change" else ""
        out[kind.replace("_", " ")] = [f"{v:{sign}.3f} [{lo:{sign}.3f}, {hi:{sign}.3f}]" for v, lo, hi in
                                       zip(tab[kind], tab[f"{kind}_low"], tab[f"{kind}_high"])]
    first = kinds[0]
    if f"{first}_vs_{BASELINE}" in tab:
        out[f"vs {BASELINE}"] = [f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]" if m != BASELINE else "-" for m, v, lo, hi in
                                 zip(tab.measure, tab[f"{first}_vs_{BASELINE}"],
                                     tab[f"{first}_vs_{BASELINE}_low"], tab[f"{first}_vs_{BASELINE}_high"])]
    return out


def distributions(ev: pd.DataFrame) -> pd.DataFrame:
    """Per format, category and measure: how many rows, and where their scores sit."""
    rows = []
    for (t, cat), g in ev[ev.free_text].groupby(["type", "category"], sort=False):
        for label, c in MEASURES.items():
            v = g[c].dropna()
            rows.append(dict(type=t, category=cat, measure=label, rows=len(g), scored=len(v),
                             strings=g.loc[v.index].text.nunique(),
                             **{k: round(float(v.quantile(q)), 3) if len(v) else np.nan
                                for k, q in (("q25", .25), ("median", .5), ("q75", .75))}))
    out = pd.DataFrame(rows)
    out["category"] = pd.Categorical(out.category, CATEGORIES, ordered=True)
    return out.sort_values(["type", "category", "measure"]).reset_index(drop=True)


def figure(ev: pd.DataFrame, path: Path):
    """One panel per measure and format: the score distribution of each category.

    The four categories the report compares; uninterpretable and blank are small or
    unscored and stay in the tables. Each measure keeps its own vertical scale, shared by the
    two formats -- a cosine, a log-ratio and a log-odds do not share an axis -- so a panel says
    how one measure separates the categories, and two rows are not compared by eye.
    """
    cats = [c for c in FIGURE_CATEGORIES if c in set(ev.category)]
    formats = [t for t in frame.FREE_TEXT if (ev.type == t).any()]
    fig, axes = plt.subplots(len(MEASURES), len(formats), squeeze=False, sharex=True, sharey="row",
                             figsize=(3.4 * len(formats), 1.7 * len(MEASURES)))
    colors = plt.get_cmap("viridis")(np.linspace(.15, .85, len(cats)))
    for r, (label, c) in enumerate(MEASURES.items()):
        for k, t in enumerate(formats):
            ax = axes[r][k]
            sub = ev[(ev.type == t) & ev[c].notna()]
            data = [sub.loc[sub.category == cat, c].to_numpy() for cat in cats]
            drawn = [i for i, x in enumerate(data) if len(x)]
            box = ax.boxplot([data[i] for i in drawn], positions=drawn, widths=.6, patch_artist=True,
                             flierprops={"marker": ".", "markersize": 1, "alpha": .12},
                             medianprops={"color": "black"})
            for patch, i in zip(box["boxes"], drawn):
                patch.set_facecolor(colors[i])
            ax.set_xticks(range(len(cats)), ["\n".join(textwrap.wrap(c.replace("_", " "), 12))
                                             for c in cats])
            ax.tick_params(labelsize=7)
            ax.margins(x=.08)
            if k == 0:
                ax.set_ylabel(label, fontsize=8)
            if r == 0:
                ax.set_title(t, fontsize=9)
    fig.suptitle("Where each measure puts each response category", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, .98))
    for suffix in (".pdf", ".png"):
        fig.savefig(path.with_suffix(suffix), dpi=200)
    plt.close(fig)


def examples(ev: pd.DataFrame, questions: dict, per_reason: int, min_pool: int = 8) -> pd.DataFrame:
    """Distinct responses the measures rank against their category, or against each other.

    Ranks are within the question, over the accepted paraphrase and substantive incorrect
    responses it has, so "high" means high among the responses that question actually
    received. Three reasons, none of which names a measure: an error every measure ranks
    above the question's median, an accepted answer every measure ranks below it, and the
    response the measures rank most differently from each other.

    Only questions with both categories and at least ``min_pool`` distinct responses are
    drawn from. A question answered three ways ranks everything near the top, so without
    that floor all three reasons fill up with responses whose rank means nothing.
    """
    pool = ev[ev.free_text & ev.category.isin(["accepted_paraphrase", "substantive_error"])
              & ev[list(MEASURES.values())].notna().all(axis=1)].copy()
    by_q = pool.groupby("qid")
    pool = pool[by_q.text.transform("nunique").ge(min_pool) & by_q.category.transform("nunique").eq(2)].copy()
    ranks = pd.DataFrame({label: pool.groupby("qid")[c].rank(pct=True)
                          for label, c in MEASURES.items()}, index=pool.index)
    pool = pool.assign(lowest_rank=ranks.min(axis=1), highest_rank=ranks.max(axis=1))
    pool["spread"] = pool.highest_rank - pool.lowest_rank
    pool["ranked_highest"] = ranks.idxmax(axis=1)
    pool["ranked_lowest"] = ranks.idxmin(axis=1)
    pool = pd.concat([pool, ranks.add_suffix(" rank")], axis=1)
    # One row per distinct string: repeated transactions of it carry the same scores.
    uniq = (pool.groupby(["qid", "text"], sort=False).first()
            .join(pool.groupby(["qid", "text"], sort=False).size().rename("transactions")).reset_index())
    picks = {
        "error every measure ranks high": uniq[uniq.category.eq("substantive_error")].nlargest(
            per_reason, ["lowest_rank", "spread"]),
        "accepted answer every measure ranks low": uniq[uniq.category.eq("accepted_paraphrase")].nsmallest(
            per_reason, ["highest_rank", "spread"]),
        "measures disagree most": uniq.nlargest(per_reason, "spread"),
    }
    out = pd.concat([p.assign(reason=r) for r, p in picks.items()])
    out["stem"] = out.qid.map(lambda q: questions[q]["stem"])
    # " / ", not " | ": these strings are printed inside markdown table cells.
    out["accepted"] = out.qid.map(lambda q: " / ".join(questions[q]["references"]))
    out["pool"] = out.qid.map(pool.groupby("qid").text.nunique())
    cols = ["reason", "type", "category", "stem", "accepted", "text", "transactions", "pool",
            "ranked_highest", "highest_rank", "ranked_lowest", "lowest_rank", "spread",
            *[f"{m} rank" for m in MEASURES], *MEASURES.values()]
    return out[cols].round(3).reset_index(drop=True)


def agreement_between(ev: pd.DataFrame, min_rows: int = 5) -> pd.DataFrame:
    """Within-question Spearman correlation between each pair of measures, averaged over questions
    weighted by their rows: among substantive errors, and among every scored free-text response.

    The first says whether the families order two wrong answers the same way. The second is the
    contrast: on the accept-or-reject split every measure agrees with every other, so agreement
    there says nothing about ordering within errors.
    """
    cols = list(MEASURES.values())
    rows = []
    for population, mask in [("substantive errors", ev.category.eq("substantive_error")),
                             ("all scored responses", ev.category.isin(SCORED))]:
        d = ev[mask & ev.free_text & ev[cols].notna().all(axis=1)]
        total, acc, weight = 0, np.zeros((len(cols), len(cols))), np.zeros((len(cols), len(cols)))
        for _, g in d.groupby("qid"):
            if len(g) < min_rows:
                continue
            # a measure constant within the question has no rank correlation there; that
            # pair simply gets no weight from the question
            c = g[cols].rank().corr().to_numpy()
            ok = ~np.isnan(c)
            acc[ok] += c[ok] * len(g)
            weight[ok] += len(g)
            total += len(g)
        m = pd.DataFrame(acc / weight, index=list(MEASURES), columns=list(MEASURES))
        rows.append(m.assign(population=population, rows=total).rename_axis("measure").reset_index())
    return pd.concat(rows)


def criterion(ev: pd.DataFrame, n_boot: int, seed: int) -> tuple[pd.DataFrame, dict]:
    """Within a question, do errors by students who do better elsewhere stand higher?

    The criterion is the student's accuracy on the course's other standards: every graded
    multiple-choice, fill-in and short-answer response, blanks counted wrong, leaving out the
    error's own standard, for students with at least ABILITY_MIN such responses. It lies outside
    every measure and every label, and it cannot share the question's key. Each measure's
    within-question z-score among substantive errors (``within_question_z`` over all of them, the
    standardized measure of Parts 2 and 3) is regressed on the criterion, both centred within the
    question, on the errors all six z-scores cover, so the slope is how much higher an error stands
    among its question's errors, in the question's spreads, per standard deviation of the criterion.

    The variants take the error's log length out as well, measure the criterion against the
    student's classmates, keep each student's first error on a question, or keep one stage.
    Intervals resample question groups and students at once, each row weighted by both draws,
    because the same students err on many questions; differences from the baseline use the same
    draws.
    """
    cols = list(MEASURES.values())
    right = ev.Outcome.eq("1").astype(float)
    per = right.groupby([ev[STUDENT], ev[STANDARD]]).agg(["sum", "count"])
    total = per.groupby(level=0).sum()
    other = total.reindex(per.index.get_level_values(0)).to_numpy() - per.to_numpy()
    ability = pd.Series(np.where(other[:, 1] >= ABILITY_MIN, other[:, 0] / np.maximum(other[:, 1], 1), np.nan),
                        index=per.index)
    overall = total["sum"] / total["count"]
    classes = ev.groupby(STUDENT)["Class"].first()
    class_mean = overall.groupby(classes.reindex(overall.index)).mean()

    err = ev[ev.category.eq("substantive_error") & ev[cols].notna().all(axis=1)].copy()
    z = within_question_z(err[cols], err.qid, np.ones(len(err), bool))
    err["ability"] = ability.reindex(pd.MultiIndex.from_arrays([err[STUDENT], err[STANDARD]])).to_numpy()
    keep = err.ability.notna() & z.notna().all(axis=1)
    err, z = err[keep].sort_values("Time", kind="stable"), z[keep]
    z = z.loc[err.index].to_numpy()
    mu, sd = err.ability.mean(), err.ability.std()
    err["ability_z"] = (err.ability - mu) / sd
    err["ability_class"] = (err.ability - err[STUDENT].map(classes).map(class_mean)) / sd
    err["log_length"] = np.log(err.text.str.len())
    everything = np.ones(len(err), bool)
    variants = [("all errors", everything, "ability_z", []),
                ("length taken out", everything, "ability_z", ["log_length"]),
                ("against classmates", everything, "ability_class", []),
                ("first error per student and question", ~err.duplicated([STUDENT, "qid"]).to_numpy(), "ability_z", []),
                *((f"{name} errors", err["CF (Stage)"].isin(stages).to_numpy(), "ability_z", [])
                  for name, stages in STAGES.items())]

    g, s = pd.factorize(err.qgroup)[0], pd.factorize(err[STUDENT])[0]
    rng = np.random.default_rng(seed)
    draws = [(np.ones(g.max() + 1), np.ones(s.max() + 1))] + [
        (np.bincount(rng.integers(0, g.max() + 1, g.max() + 1), minlength=g.max() + 1).astype(float),
         np.bincount(rng.integers(0, s.max() + 1, s.max() + 1), minlength=s.max() + 1).astype(float))
        for _ in range(n_boot)]
    names, base = list(MEASURES), list(MEASURES).index(BASELINE)
    rows = []
    for variant, mask, x, controls in variants:
        e, zz = err[mask], z[mask]
        q = pd.factorize(e.qid)[0]
        nq = q.max() + 1
        X = e[[x, *controls]].to_numpy(float)       # the criterion first, then what is taken out
        slopes = np.empty((len(draws), len(names)))
        for b, (wg, ws) in enumerate(draws):
            w = wg[g[mask]] * ws[s[mask]]
            wq = np.maximum(np.bincount(q, w, nq), 1e-12)
            xc = X - np.column_stack([np.bincount(q, w * X[:, j], nq) / wq for j in range(X.shape[1])])[q]
            zc = zz - np.column_stack([np.bincount(q, w * zz[:, j], nq) / wq for j in range(zz.shape[1])])[q]
            slopes[b] = np.linalg.solve((xc * w[:, None]).T @ xc, (xc * w[:, None]).T @ zc)[0]
        sizes = np.bincount(q)
        for j, name in enumerate(names):
            diff = slopes[:, j] - slopes[:, base]
            rows.append({"variant": variant, "measure": name, "errors": len(e), "students": e[STUDENT].nunique(),
                         "questions": int((sizes >= 2).sum()), "slope": round(slopes[0, j], 4),
                         "low": round(np.percentile(slopes[1:, j], 2.5), 4), "high": round(np.percentile(slopes[1:, j], 97.5), 4),
                         f"vs_{BASELINE}": round(diff[0], 4), f"vs_{BASELINE}_low": round(np.percentile(diff[1:], 2.5), 4),
                         f"vs_{BASELINE}_high": round(np.percentile(diff[1:], 97.5), 4)})
    info = {"students": int(ability.dropna().index.get_level_values(0).nunique()), "mean": mu, "sd": sd,
            "errors": len(err), "all errors": int(ev.category.eq("substantive_error").sum())}
    return pd.DataFrame(rows), info


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS,
                   help="results root; the frame is read from <root>/input/")
    p.add_argument("--out", type=Path, help="where the report goes; default <root>/part1[/labels-<set>]/validity")
    p.add_argument("--labels", type=Path, help=LABELS_HELP)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--examples", type=int, default=6, help="distinct responses per inspection reason")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    ev, questions, meta = build(args.root, args.labels)
    out = args.out or frame.part1_dir(args.root, meta["set"], "validity")
    out.mkdir(parents=True, exist_ok=True)

    counts = (ev[ev.free_text].groupby(["type", "category"]).size().unstack(fill_value=0)
              .reindex(columns=CATEGORIES, fill_value=0))
    counts.to_csv(out / "categories.csv")

    ft, cat = ev.free_text.to_numpy(), ev.category.to_numpy()
    tables = {}
    for name, (pos_cat, neg_cat) in BOUNDARIES.items():
        for t in (*frame.FREE_TEXT, "free text"):
            sub = ft & (ev.type.to_numpy() == t) if t != "free text" else ft
            tables[name, t] = contrast = auc_table(ev, MEASURES, sub & (cat == pos_cat), sub & (cat == neg_cat),
                                                   args.n_boot, args.seed)
            contrast.insert(0, "type", t)
            contrast.insert(0, "contrast", name)
    pd.concat(tables.values()).to_csv(out / "agreement.csv", index=False)
    # The rows repeat strings: under massed practice a student answers one question up to twelve
    # times, and a common wrong answer is typed by many students. Both boundaries again with one
    # response per student and question (the first), and with one row per distinct string.
    typed = ev[ev.free_text & ev.text.ne("")].sort_values("Time", kind="stable")
    robust = []
    for version, keys in [("first response per student and question", [STUDENT, "qid"]),
                          ("distinct strings", ["qid", "text", "category"])]:
        keep = ev.index.isin(typed.index[~typed.duplicated(keys)])
        for name, (pos_cat, neg_cat) in BOUNDARIES.items():
            for t in frame.FREE_TEXT:
                sub = keep & (ev.type.to_numpy() == t)
                robust.append(auc_table(ev, MEASURES, sub & (cat == pos_cat), sub & (cat == neg_cat), args.n_boot,
                                        args.seed).assign(rows=version, contrast=name, type=t))
    robust = pd.concat(robust)
    robust.to_csv(out / "agreement_robustness.csv", index=False)

    # A category is a property of a transaction, not of a string, so one string can sit on
    # both sides of the grading boundary if the platform graded it both ways. Every measure
    # gives it one score, so those rows are an error term no measure can beat; the report
    # says how many there are rather than dropping them.
    pool = ev[ft & np.isin(cat, ["accepted_paraphrase", "substantive_error"])]
    graded_both = pool.groupby(["qid", "text"]).category.transform("nunique").gt(1)

    dist = distributions(ev)
    dist.to_csv(out / "distributions.csv", index=False)
    figure(ev[ev.free_text], out / "distributions")
    ex = examples(ev, questions, args.examples)
    ex.to_csv(out / "examples.csv", index=False)
    between = agreement_between(ev)
    between.to_csv(out / "measure_agreement.csv", index=False)
    crit, info = criterion(ev, args.n_boot, args.seed)
    crit.to_csv(out / "criterion.csv", index=False)

    grading, abstention = BOUNDARIES
    lines = [f"# Part 1: what the measures capture ({out})", "",
             f"{meta['rows']} multiple-choice, fill-in and short-answer transactions on {meta['questions']} questions "
             f"in {meta['qgroups']} question groups, every scored question in the frame. Response form comes from "
             f"the `{meta['classifier']}` classifier over {meta['labeled_keys']} distinct free-text "
             "question/string pairs; grading and the accepted-answer match come from the platform "
             "and the frame. No quality score is read while a category is assigned.", "",
             "| category | definition |", "|:---|:---|",
             *[f"| {k} | {v} |" for k, v in DEFINITIONS], "",
             "Free-text transactions by format and category:", "", counts.to_markdown(), "",
             "Multiple choice has no response form, so it enters only the criterion, through the grades. "
             "Blank responses are counted and never scored.", "",
             "## 1. Where each measure puts each category", "",
             "![score distributions by category](distributions.png)", "",
             "The figure shows four categories; uninterpretable responses are in the tables, and blank "
             "responses have no text to score. Median score in each category (`distributions.csv` "
             "carries the quartiles and the counts):", ""]
    for t in frame.FREE_TEXT:
        piv = (dist[dist.type.eq(t)].pivot(index="measure", columns="category", values="median")
               .reindex(index=list(MEASURES), columns=[c for c in SCORED if c in set(dist.category)]))
        lines += [f"**{t}**", "", piv.to_markdown(), ""]
    lines += ["Inspected responses. Ranks are within the question, over its accepted paraphrase and "
              "substantive incorrect responses, so a rank of 1.00 is the highest-scored of them:", ""]
    for reason, g in ex.groupby("reason", sort=False):
        lines += [f"*{reason}*", "",
                  g[["type", "category", "accepted", "text", "pool", "ranked_highest", "highest_rank",
                     "ranked_lowest", "lowest_rank"]].to_markdown(index=False), ""]
    lines += ["## 2. Two category boundaries", "",
              "Within-question AUC: each question's AUC over its own transactions, averaged over the "
              "questions holding both categories. Intervals resample question groups; the difference from "
              f"{BASELINE} uses the same draws. Every row is one all six measures score, and `coverage` is "
              "the share a measure scored before that restriction. The length-matched AUC counts only the "
              f"pairs whose two responses fall in the same {LEN_BIN}-character length bin of their question; "
              "`length change` is it minus the within-question AUC on the same questions.", ""]
    for name, heading in [(grading, "Accepted paraphrase over substantive error: agreement with the grader"),
                          (abstention, "Substantive error over explicit non-answer: an attempt over an abstention")]:
        lines += [f"### {heading}", ""]
        for t in frame.FREE_TEXT:
            tab = tables[name, t]
            lines += [f"**{t}** ({tab.n_pos.iloc[0]} vs {tab.n_neg.iloc[0]} rows, {tab.questions.iloc[0]} questions "
                      f"with both; length matching keeps {tab.pair_share.iloc[0]:.0%} of the pairs, on "
                      f"{tab.length_questions.iloc[0]} questions)", "",
                      show(tab, ("within", "length_matched", "length_change")).to_markdown(index=False), ""]
        if name == grading:
            lines += ["This boundary is agreement with the grader's decision, not evidence about ordering "
                      "among errors: a measure can recover the grade and still order two wrong answers "
                      "arbitrarily. Section 3 is the part that speaks to ordering.", "",
                      f"{int(graded_both.sum())} of {len(pool)} rows ({graded_both.mean():.2%}, over "
                      f"{pool[graded_both].text.nunique()} distinct string(s)) are strings the platform graded "
                      "both ways on the same question, so they appear in both classes carrying one score. "
                      "They are kept, and they bound every measure equally.", ""]
        else:
            lines += ["Oriented so that above 0.5 a measure scores an attempted answer above an abstention. This "
                      "tests expressed answer content, not a claim that an attempt always reflects more "
                      "knowledge than an abstention.", ""]
    main_auc = pd.concat([tables[name, t] for name in BOUNDARIES for t in frame.FREE_TEXT])
    lines += ["### The same boundaries without repeated rows", "",
              "Within-question AUC with one response per student and question (the first), and with one row per "
              "distinct string, beside the transaction-weighted value; `largest change` is the largest absolute "
              "difference from it over the two boundaries and formats.", ""]
    for version, g in robust.groupby("rows", sort=False):
        m = g.merge(main_auc, on=["contrast", "type", "measure"], suffixes=("", "_all"))
        wide = m.pivot_table(index="measure", columns=["contrast", "type"], values="within", sort=False)
        wide.columns = [f"{'paraphrase > error' if c == grading else 'error > non-answer'}, "
                        f"{'FIB' if t == 'Fill in Blank' else 'SHA'}" for c, t in wide.columns]
        wide["largest change"] = (m.within - m.within_all).abs().groupby(m.measure).max()
        lines += [f"**{version}**", "", wide.reindex(list(MEASURES)).round(3).to_markdown(), ""]
    lines += ["## 3. How the measures order errors within a question", "",
              "Parts 2 and 3 model each measure's within-question z-score among substantive errors, so "
              "what matters there is how a measure orders the wrong answers to one question. How much of "
              "a score belongs to the question, and whether a student's standing is a property of the "
              "student, is `../profiles/report.md`.", "",
              "### Agreement between measures", "",
              "Within-question Spearman correlation, averaged over questions with at least five rows and "
              "weighted by their rows. Among all scored responses the accept-or-reject split dominates "
              "and every pair agrees; among substantive errors it says whether two measures order the "
              "same wrong answers the same way.", ""]
    for population, g in between.groupby("population", sort=False):
        lines += [f"**{population}** ({int(g.rows.iloc[0])} rows)", "",
                  g.set_index("measure")[list(MEASURES)].round(2).to_markdown(), ""]
    main_rows = crit[crit.variant.eq("all errors")]
    variants = crit.assign(cell=[f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]" for v, lo, hi in zip(crit.slope, crit.low, crit.high)])
    sizes = crit.drop_duplicates("variant").set_index("variant")[["errors", "students", "questions"]]
    lines += ["### The criterion: the student's accuracy on the other standards", "",
              f"{info['students']} students have at least {ABILITY_MIN} graded multiple-choice, fill-in and "
              "short-answer responses on the course's other standards; their accuracy there has a mean of "
              f"{info['mean']:.3f} and a standard deviation of {info['sd']:.3f} over the {info['errors']} "
              f"substantive errors (of {info['all errors']}) whose six z-scores are defined and whose student "
              "has a criterion. The slope is the change in an error's within-question z-score per standard "
              "deviation of the criterion, both centred within the question. Intervals resample question "
              "groups and students at once.", "",
              pd.DataFrame({"measure": main_rows.measure,
                            "slope": [f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]" for v, lo, hi in
                                      zip(main_rows.slope, main_rows.low, main_rows.high)],
                            f"vs {BASELINE}": [f"{v:+.3f} [{lo:+.3f}, {hi:+.3f}]" if m != BASELINE else "-"
                                               for m, v, lo, hi in zip(main_rows.measure, main_rows[f"vs_{BASELINE}"],
                                                                       main_rows[f"vs_{BASELINE}_low"],
                                                                       main_rows[f"vs_{BASELINE}_high"])]})
              .to_markdown(index=False), "",
              "The same slope under each variant: the error's log length taken out as well, the criterion "
              "measured against the mean of the student's class, each student's first error on a question "
              "only, and one stage at a time.", "",
              variants.pivot(index="variant", columns="measure", values="cell")
              .reindex(index=list(sizes.index), columns=list(MEASURES)).join(sizes).to_markdown(), "",
              "## Supplementary", "",
              "Pooled AUC on the same boundaries -- one AUC over all rows, ignoring the question, which mixes "
              "separating the classes within a question with separating easy questions from hard ones:", ""]
    for name in BOUNDARIES:
        for t in (*frame.FREE_TEXT, "free text"):
            lines += [f"**{name}, {t}**", "", show(tables[name, t], ("pooled",)).to_markdown(index=False), ""]
    lines += ["Both free-text formats at once, within-question:", ""]
    for name in BOUNDARIES:
        lines += [f"**{name}**", "", show(tables[name, "free text"]).to_markdown(index=False), ""]
    text = "\n".join(lines)
    (out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
