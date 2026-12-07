"""Part 3 at the post-tests: does the affinity of a student's last learning error forecast their test performance?

``prediction.py`` forecasts the next learning response. This runs the same experiment on the two
tests that closed the course, which no feedback preceded: a median of 2 and 28 days after a spaced
standard's last trial, and 31 and 54 days after a massed standard's session. Every post-test and
delayed post-test response enters, in all four formats, and its history is the student's record
on the standard through the end of learning (``prediction.histories``: the pre-test and learning
responses, so the delayed test never sees the post-test). Both tests read the same predictors, so
one predictor is evaluated at two distances.

The models are ``prediction.py``'s (``make_design``): AFM, PFA, PFA + recency, PFA + recency +
kinds (the control), each measure's affinity term added to the control, and Edit similarity + Jev
closeness together. Two base columns exist at the tests only. Every model carries the log days
since the student's last response on the standard (the last learning response, or the pre-test
for a student who never practised the standard; zero without a prior response), since the
schedules were tested at very different lags. A third outcome, the delayed test given the
post-test, adds the share correct and log count of the student's earlier post-test responses on
the standard (zero without one). The z-scale is Part 2's: within question over every
learning-stage eligible error.

A student who never practised the standard enters with the pre-test as their history, or with an
empty history and the no-prior-response flag on, as a first exposure does in the practice
experiment. The affinity term is zero without a prior scored error on the standard, and the
scored-error count in the kinds block handles those rows.

Two answers per measure. The forecast: out-of-fold log loss and RMSE against the rung below or the
control, on five folds of students for the pooled models and five folds of student-standard units
for the models with ridge student intercepts (a held-out row is a new standard for a student
whose other standards were seen), on every row and on the design's subsets, as paired bootstraps
over students and question groups (``prediction.evaluate``). The association: each coefficient
fitted on every row of the outcome, per question spread, with an interval clustered by students
and by question groups, and the in-sample change in log loss it buys, which bounds what an
out-of-fold comparison could find.

Run: python scripts/eval/part3/retention.py [results] --name <run> [--labels DIR] [--folds 5] [--n-jobs N]
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "prepare"))   # scripts/prepare/: the frame and the labels
sys.path.insert(0, str(Path(__file__).parents[1] / "shared"))   # scripts/eval/shared/: the loader
sys.path.insert(0, str(Path(__file__).parent))                   # scripts/eval/part3/: the histories and the ladder
import build_frames as frame
from classify_responses import LABELS_HELP, load_labels
from observations import MEASURES, TX_PATH, Z_CLIP, Z_SUPPORT, load_observations
from prediction import (
    CONTROL,
    HISTORY_STAGES,
    LADDER,
    NESTED,
    QGROUP,
    STANDARD,
    STUDENT,
    evaluate,
    fit_variant,
    histories,
    prior_history,
    prior_recent,
)

OUTCOMES = {"post-test": ("post-test", ["log_lag"]),   # outcome -> (stage, base columns)
            "delayed post-test": ("post-post-test", ["log_lag"]),
            "delayed post-test given post-test": ("post-post-test", ["log_lag", "post_share", "log_post_n"])}
VARIANTS = {"pooled": (STUDENT, False), "student_effects": ("unit", True)}   # the folds' key, student intercepts
FORECASTS = [*LADDER, *MEASURES, NESTED]
ASSOCIATION = [CONTROL, *MEASURES, NESTED]


def test_rows(tx):
    """Every post-test and delayed post-test response in each student's time order, with its
    history on the standard (``histories`` on the learning-stage z-scale) and the base columns,
    the columns the subsets need, and the z-scale's summary."""
    if not tx.Outcome.isin(["0", "1"]).all():
        raise ValueError("Every outcome must be 0 or 1")
    tx = tx.assign(Time=pd.to_datetime(tx.Time, errors="raise")).sort_values([STUDENT, "Time"], kind="stable")
    tx = tx.reset_index(drop=True)
    spacing = tx["Condition Name"].map({"wide": "spaced", "narrow": "massed"})
    if spacing.isna().any() or not tx["Condition Name.1"].isin(["low", "high"]).all():
        raise ValueError("Unexpected condition names; expected wide/narrow and low/high")
    tx["spacing"] = spacing
    tx["condition"] = spacing + ", " + tx["Condition Name.1"] + " variability"   # the test row's own, as encounters names it
    complete = np.isfinite(tx[list(MEASURES.values())].to_numpy(float)).all(axis=1)
    eligible = tx.Outcome.eq("0") & tx.free_text & tx.classification.eq("substantive_attempt") & complete
    learning = tx["CF (Stage)"].eq("learning")
    hist, _, scaling = histories(tx, eligible, eligible & learning)
    keys = [STUDENT, STANDARD]
    # The lag: days since the most recent pre-test or learning response on the standard, strictly
    # earlier, as ``histories`` reads the record.
    seconds = pd.DataFrame({"t": (tx.Time - pd.Timestamp("1970-01-01")).dt.total_seconds()})
    last = prior_recent(tx, seconds, tx["CF (Stage)"].isin(HISTORY_STAGES), keys).t
    hist["log_lag"] = np.where(hist.opportunity.gt(0), np.log1p((seconds.t - last).clip(lower=0) / 86400), 0.0)
    # The share correct and log count of the strictly earlier post-test responses on the
    # standard, which the third outcome's delayed-test rows read; zero without one.
    post = tx["CF (Stage)"].eq("post-test")
    before = prior_history(tx, pd.DataFrame({"n": post, "k": post & tx.correct}).astype(float), keys)
    hist["post_share"] = (before.k / before.n.where(before.n.gt(0))).fillna(0)
    hist["log_post_n"] = np.log1p(before.n)
    tests = tx["CF (Stage)"].isin([stage for stage, _ in OUTCOMES.values()]).to_numpy()
    rows, hist = tx[tests].reset_index(drop=True), hist[tests].reset_index(drop=True)
    rows["unit"] = rows[STUDENT] + " | " + rows[STANDARD]
    rows["prior_eligible_errors"] = hist.eligible.to_numpy()
    rows["days_since_history"] = np.where(hist.opportunity.gt(0), np.expm1(hist.log_lag), np.nan)
    practised = tx[learning].groupby(keys)[QGROUP].agg(set)   # the question groups the student practised on the standard
    rows["practised_standard"] = pd.MultiIndex.from_frame(rows[keys]).isin(practised.index)
    rows["practised_qgroup"] = [q in practised.get((s, k), ()) for s, k, q in zip(rows[STUDENT], rows[STANDARD], rows[QGROUP])]
    rows["history"] = np.select([hist.opportunity.eq(0), ~rows.practised_standard], ["none", "pre-test only"], "learning")
    return rows, hist, scaling


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS)
    p.add_argument("--name", required=True)
    p.add_argument("--labels", type=Path, help=LABELS_HELP)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=1, help="worker processes for the model fits; -1 for every core")
    args = p.parse_args()
    if args.folds < 2 or args.bootstrap < 1:
        p.error("Invalid fold or bootstrap count")
    if Path(args.name).name != args.name or args.name in (".", ".."):
        p.error("Run name must be one directory name")
    out = args.root / "part3" / args.name
    if out.exists():
        p.error(f"Run exists: {out}; choose a new name")
    tx = load_observations(args.root, args.labels)
    labels, classification = load_labels(args.root, args.labels)
    rows, hist, scaling = test_rows(tx)
    out.mkdir(parents=True)
    labels.to_parquet(out / "classification_labels.parquet", index=False)
    # One fold per student and one per unit, shared by the three outcomes.
    rng = np.random.default_rng(args.seed)
    for key, _ in VARIANTS.values():
        levels = np.sort(rows[key].unique())
        rows[f"fold:{key}"] = rows[key].map(dict(zip(rng.permutation(levels), np.arange(len(levels)) % args.folds)))
    meta = {"configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "classifier": classification, "status": "running", "inputs": {}, "score_scaling": scaling,
            "model": "the prediction.py ladder at the tests: student (unit folds) + standard + question group (ridge) "
                     "+ format + condition intercepts + log lag (+ post-test share and log count for the third "
                     "outcome); slopes per standard (ridge) plus condition; AFM -> PFA -> PFA + recency -> "
                     "PFA + recency + kinds (the control) -> + the last learning error's affinity; histories read "
                     "at the end of learning",
            "outcomes": {}}
    inputs = [TX_PATH, args.root / "input/candidates.parquet", Path(__file__), Path(__file__).parent / "prediction.py",
              Path(classification["path"]) / "labels.parquet", Path(__file__).parents[1] / "shared" / "observations.py"]
    inputs += sorted((args.root / frame.SCORES).glob("*/*.parquet"))
    for path in inputs:
        meta["inputs"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    all_metrics, fits, all_terms, tables = [], [], [], []
    for outcome, (stage, base) in OUTCOMES.items():
        mask = rows["CF (Stage)"].eq(stage).to_numpy()
        r, h = rows[mask].reset_index(drop=True), hist[mask].reset_index(drop=True)
        everything, practised = np.ones(len(r), bool), r.practised_qgroup.to_numpy()
        # Subsets fixed by the model's structure and the design: the term is zero without a prior
        # scored error; a practised question group repeats a fact met in learning; massed
        # standards were tested weeks after their one session.
        subsets = {"all": everything,
                   "with_prior_scored_error": r.prior_eligible_errors.gt(0).to_numpy(),
                   "no_prior_scored_error": r.prior_eligible_errors.eq(0).to_numpy(),
                   "practised_question_group": practised, "unpractised_question_group": ~practised,
                   "massed": r.spacing.eq("massed").to_numpy(), "spaced": r.spacing.eq("spaced").to_numpy()}
        table = r[[STUDENT, "Time", "CF (Question ID)", QGROUP, STANDARD, "condition", "history", "practised_qgroup",
                   "prior_eligible_errors", "Outcome", f"fold:{STUDENT}", "fold:unit"]].assign(outcome=outcome)
        for variant, (key, student_effects) in VARIANTS.items():
            print(f"{outcome} / {variant}:", flush=True)
            fold = r[f"fold:{key}"].to_numpy()
            folds = [(fold != k, fold == k, f"fold {k + 1}") for k in range(args.folds)]
            predictions, diagnostics, _, _ = fit_variant(r, h, folds, FORECASTS, student_effects, args.n_jobs,
                                                         base=base, terms=False)
            _, whole, terms, _ = fit_variant(r, h, [(everything, everything, "every row")], ASSOCIATION,
                                             student_effects, args.n_jobs, base=base)
            loss = {d["model"]: d["train_log_loss"] for d in whole}
            terms["in_sample_delta_log_loss"] = [loss[m] - loss[CONTROL] for m in terms.model]
            all_terms.append(terms.assign(outcome=outcome, variant=variant))
            fits += [{"outcome": outcome, "variant": variant, **d} for d in diagnostics + whole]
            for name, prediction in predictions.items():
                table[f"{variant}:{name}"] = prediction
            all_metrics.append(evaluate(predictions, r, subsets, args.bootstrap, args.seed)
                               .assign(outcome=outcome, variant=variant))
        tables.append(table)
        meta["outcomes"][outcome] = {
            "rows": len(r), "students": int(r[STUDENT].nunique()), "units": int(r.unit.nunique()),
            "correct": float(r.Outcome.eq("1").mean()), "base": base,
            "rows_with_prior_scored_error": int(subsets["with_prior_scored_error"].sum()),
            "rows_by_history": r.history.value_counts().to_dict(),
            "median_days_since_learning": {k: float(r.loc[r.history.eq("learning") & r.spacing.eq(k), "days_since_history"]
                                                    .median()) for k in ("spaced", "massed")},
            "practised_qgroup_share": float(practised.mean()),
            "rows_with_post_test": int(h.log_post_n.gt(0).sum()) if "post_share" in base else None}
    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    terms = pd.concat(all_terms, ignore_index=True)
    terms.to_csv(out / "terms.csv", index=False)
    fits = pd.DataFrame(fits)
    fits.to_csv(out / "fits.csv", index=False)
    pd.concat(tables, ignore_index=True).to_parquet(out / "predictions.parquet", index=False)
    meta["status"] = "complete"
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    write_report(out, meta, metrics, terms, args, classification)
    print(out / "report.md")


def write_report(out, meta, metrics, terms, args, classification):
    """The run's report: the population, then per outcome the ladder, each measure against the
    control on every subset, the paired contrasts and the association."""
    pop = pd.DataFrame({o: {"responses": v["rows"], "students": v["students"], "units": v["units"],
                            "correct": round(v["correct"], 3),
                            "with a prior scored error": v["rows_with_prior_scored_error"],
                            "history: learning": v["rows_by_history"].get("learning", 0),
                            "history: pre-test only": v["rows_by_history"].get("pre-test only", 0),
                            "history: none": v["rows_by_history"].get("none", 0),
                            "median days since learning, spaced": round(v["median_days_since_learning"]["spaced"], 1),
                            "median days since learning, massed": round(v["median_days_since_learning"]["massed"], 1),
                            "practised question group": round(v["practised_qgroup_share"], 3)}
                        for o, v in meta["outcomes"].items()}).T
    jev = meta["score_scaling"]["Jev closeness"]

    def cell(d, lo, hi, f):
        return f"{d:+.{f}f} [{lo:+.{f}f}, {hi:+.{f}f}]"

    lines = [f"# Part 3 at the post-tests ({classification['set']})", "",
             "Every post-test and delayed post-test response, all four formats. Each response's history is the "
             "student's record on the standard through the end of learning (the pre-test and learning responses), "
             "read by `prediction.histories`, so both tests read the same predictors and the delayed test never sees "
             "the post-test. A student who never practised the standard has the pre-test as their history, or an "
             "empty history with the no-prior-response flag on. The affinity term is the within-question z-score of "
             "the last scored substantive error on the standard, each question's mean and spread over every "
             f"learning-stage eligible error ({jev['questions']:,} questions with a spread; "
             f"{jev['eligible_errors_without_z']:,} pre-test and learning errors on questions without one enter as "
             f"zero; support {Z_SUPPORT}, winsorized at ±{Z_CLIP:g}); zero without a prior scored error.", "",
             pop.to_markdown(), "",
             "The models are `prediction.py`'s ladder, AFM, PFA, PFA + recency and PFA + recency + kinds (the "
             "control), each with standard, ridge question-group, format and condition intercepts and every count's "
             "slope the standard's ridge rate plus the condition's offset, and each measure added to the control. "
             "Every model also carries the log days since the last response on the standard (zero without one); the "
             "third outcome adds the student's post-test share and log count on the standard (zero without a "
             "post-test). Column scales and vocabularies come from the training folds.", "",
             f"**The forecast**: out-of-fold log loss (and RMSE) on {args.folds} folds of students for the pooled models and "
             f"{args.folds} folds of student-standard units for the models with ridge student intercepts, each rung "
             "against the rung below it (AFM against the control) and each measure against the control. Negative "
             f"favours the named model. Intervals are paired percentile bootstraps ({args.bootstrap} draws) that "
             "resample students and question groups together, conditional on the fitted models, pointwise and "
             "unadjusted.", "",
             "**The association**: each measure's coefficient fitted on every row of the outcome, the change in the "
             "log-odds of a correct answer per question spread of the last error's z-score, with 95% intervals "
             "clustered by students and by question groups. `in-sample` is the change in mean log loss the term "
             "buys on those rows, which bounds what the out-of-fold comparison could find.", ""]
    for outcome in meta["outcomes"]:
        m = metrics[metrics.outcome.eq(outcome)]
        lines += [f"## {outcome}", ""]
        ladder = m[m.subset.eq("all") & m.model.isin(LADDER)].copy()
        ladder["delta"] = [cell(d, lo, hi, 6) for d, lo, hi in zip(ladder.delta_log_loss, ladder.delta_ci_low, ladder.delta_ci_high)]
        wide = ladder.pivot(index="model", columns="variant", values="delta").reindex(LADDER)
        for column in ("log_loss", "rmse", "auc"):
            wide = wide.join(ladder.pivot(index="model", columns="variant", values=column)
                             .rename(columns=lambda v, c=column: f"{c}, {v}").round(6))
        lines += ["**The ladder**, every response, out of fold:", "", wide.to_markdown(), ""]
        for variant in VARIANTS:
            v = m[m.variant.eq(variant) & ~m.model.isin(LADDER[:-1]) & ~m.subset.isin(["active_minus_zero", "paired"])].copy()
            v["delta"] = [cell(d, lo, hi, 6) for d, lo, hi in zip(v.delta_log_loss, v.delta_ci_low, v.delta_ci_high)]
            counts = v.groupby("subset", sort=False).n.first()
            wide = v.pivot(index="model", columns="subset", values="delta").reindex([CONTROL, *MEASURES, NESTED])
            wide = wide[list(counts.index)]
            wide.columns = [f"{c} (n={int(counts[c]):,})" for c in wide.columns]
            everything = v[v.subset.eq("all")].set_index("model")
            wide.insert(0, "log loss", everything.log_loss.round(6))
            wide.insert(1, "rmse", everything.rmse.round(6))
            wide.insert(2, "delta rmse, all", pd.Series([cell(d, lo, hi, 6) for d, lo, hi in zip(
                everything.delta_rmse, everything.rmse_ci_low, everything.rmse_ci_high)], index=everything.index))
            wide.insert(3, "auc", everything.auc.round(6))
            extra = m[m.variant.eq(variant) & m.subset.isin(["active_minus_zero", "paired"])].copy()
            extra["delta"] = [cell(d, lo, hi, 6) for d, lo, hi in zip(extra.delta_log_loss, extra.delta_ci_low, extra.delta_ci_high)]
            lines += [f"**Each measure against the control, {variant}** (held out by "
                      f"{'student' if variant == 'pooled' else 'student-standard unit'}; the control's row is its "
                      "change against PFA + recency):", "", wide.to_markdown(), "",
                      "`active_minus_zero` (the with-prior-error delta minus the no-prior-error delta) and the paired "
                      "contrasts:", "", extra[["subset", "model", "delta"]].to_markdown(index=False), ""]
        t = terms[terms.outcome.eq(outcome) & terms.model.isin(list(MEASURES))].copy()
        t["cell"] = [cell(c, lo, hi, 3) for c, lo, hi in zip(t.coefficient, t.low, t.high)]
        wide = t.pivot(index="term", columns="variant", values="cell").reindex(list(MEASURES))
        wide = wide.join(t.pivot(index="term", columns="variant", values="in_sample_delta_log_loss")
                         .rename(columns=lambda v: f"in-sample, {v}").round(6))
        nested = terms[terms.outcome.eq(outcome) & terms.model.eq(NESTED)].copy()
        nested["cell"] = [cell(c, lo, hi, 3) for c, lo, hi in zip(nested.coefficient, nested.low, nested.high)]
        lines += ["**The association**, every response:", "", wide.to_markdown(), "",
                  f"`{NESTED}`, both terms in one model:", "",
                  nested.pivot(index="term", columns="variant", values="cell").to_markdown(), ""]
    lines += ["## Reading", "",
              "The out-of-fold comparison and the association answer different questions: whether adding the term "
              "improves a forecast of held-out responses by more than the noise of fitting it, and whether the term "
              "carries information beyond the control on these responses. At the tests the associations are smaller "
              "than the first can resolve. Both are associations among students who erred during learning, not "
              "learning effects."]
    (out / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
