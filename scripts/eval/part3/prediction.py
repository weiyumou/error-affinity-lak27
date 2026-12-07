"""Part 3: does the affinity of a student's last error improve a forecast of their next learning response?

The criterion is the student's next response while learning, forecast from their history on the
standard. One ladder of nested logistic models adds information in the order a tutor would have
it: the first three rungs read only the grades, the fourth the response-category labels, and the
affinity term the scores. Every model has student (in one variant), standard, ridge
question-group, format and condition intercepts, and every count's slope is the standard's own
ridge rate plus the condition's offset:

    AFM                    mu = ... + (gamma_k + delta_c) * T    T = prior responses on the standard
    PFA                    mu = ... + (rho_k + rho_c) * S        prior successes and failures
                                    + (psi_k + psi_c) * F
    PFA + recency          ... + the last outcome, a decayed
                                 share correct, no prior response
    PFA + recency + kinds  ... + the kinds of failure            the free-text failures by kind: scored
                                                                 substantive errors, explicit non-answers,
                                                                 blanks, uninterpretable; the control
    + affinity             ... + gamma_m * z                     the z-score of the most recent prior
                                                                 substantive error, one measure at a time

AFM is Part 2's model without the design's controls (a straight line in T, no session or position
intercepts) with the pre-test counted in T, fitted on the training sessions over every format.
Each measure is also added to PFA + kinds, the control without the recency block, so a run says
how much of the affinity's gain the recency terms take away.

A history counts the student's strictly earlier pre-test and learning responses on the standard
(``histories``); simultaneous responses never see one another. ``retention.py`` reads the same
histories and fits the same designs (``make_design``) at the two post-tests.

z is Part 2's standardized measure (``within_question_z``), with each question's mean and spread
taken over its training-period eligible errors and frozen at the origin; an error on a question
with too few of them enters as zero, which the manifest counts. The term is also zero where the
student has no prior scored error on the standard, where the scored-error count is zero too, so the
two are read together. Each measure's coefficient is reported per question spread with an interval
clustered by students and by question groups, for every last error and split by whether the last
error fell in the target's own session (minutes earlier, on a massed standard) or an earlier one.

The split is the student's own session order: sessions 1 to ``--origin`` train, later sessions
test, parameters and scales frozen, histories updated with the observed test outcomes. ``--split
calendar`` cuts at one date instead, the case a deployed system faces; ``--split course`` holds out
each course in turn (pooled variant only) and scores every learning response out of fold;
``--quality-kc qgroup`` keys the term to the question group, the last error on the same fact, with
that count as a further control. Held-out differences in log loss and in RMSE are paired bootstraps
that resample students and question groups together.

Run: python scripts/eval/part3/prediction.py [results] --name <run> [--labels DIR] [--origin 8]
       [--split session|calendar|course] [--quality-kc standard|qgroup] [--n-jobs N]
"""

import argparse
import hashlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from joblib import Parallel, delayed
from leapfit import fit_logistic
from leapfit.design import Block, Design
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

sys.path.insert(0, str(Path(__file__).parents[2] / "prepare"))   # scripts/prepare/: the frame and the labels
sys.path.insert(0, str(Path(__file__).parents[1] / "shared"))   # scripts/eval/shared/: the loader and the design clock
import build_frames as frame
from classify_responses import LABELS_HELP, load_labels
from observations import (
    CONDITIONS,
    MEASURES,
    TX_PATH,
    Z_CLIP,
    Z_SUPPORT,
    encounters,
    load_observations,
    within_question_z,
)

STUDENT = "Anon Student Id"
STANDARD = "CF (Topic Text)"
QGROUP = "CF (Question Group)"
NESTED = "Edit similarity + Jev closeness"
BY_SESSION = " by session"   # suffix of the model that splits a measure's term by the last error's session
WITHOUT_RECENCY = " without recency"   # suffix of the model that adds a measure to PFA + kinds instead of the control
PAIRED = [("Jev closeness", "Edit similarity"), (NESTED, "Edit similarity"), (NESTED, "Jev closeness")]
KINDS = ["eligible", "explicit_nonanswer", "blank", "uninterpretable"]   # the free-text failures by kind; the rest of F is multiple choice and true or false
RECENCY = ["last_outcome", "recent_share", "no_prior_response"]
RECENT_DECAY = .5   # the decayed share correct weighs a response k opportunities back by .5**k
HISTORY_STAGES = ["pre-test", "learning"]   # the responses a history counts; the post-tests read it and add nothing
LADDER = ["AFM", "PFA", "PFA + recency", "PFA + recency + kinds"]   # each rung nests the one before
CONTROL = LADDER[-1]
NO_RECENCY = "PFA + kinds"   # the control without the recency block, which each measure is also added to
BELOW = {**dict(zip(LADDER[1:], LADDER)), "AFM": CONTROL, NO_RECENCY: "PFA"}   # what a model is compared with
RIDGE, RIDGE_LEVELS = .001, 1.0   # on the ordinary columns; on the question-group, student and per-standard blocks


def prior_history(tx, increments, keys):
    """Sum strictly earlier timestamps; simultaneous responses never see one another."""
    grouped = pd.concat([tx[[*keys, "Time"]], increments], axis=1).groupby(
        [*keys, "Time"], sort=True, observed=True)[list(increments)].sum()
    before = grouped.groupby(level=list(range(len(keys)))).cumsum() - grouped
    index = pd.MultiIndex.from_frame(tx[[*keys, "Time"]])
    return before.reindex(index).reset_index(drop=True)


def prior_recent(tx, values, events, keys, decay=0):
    """The value of the most recent strictly earlier event on the keys, or zero where there is
    none; with a decay, the exponential moving average of the strictly earlier events' values.

    Events are the rows flagged in ``events``; a timestamp carrying several contributes their
    mean, so like ``prior_history`` the result does not depend on file order among tied rows.
    The average runs over the keys' timestamps, one per opportunity: an event k timestamps back
    weighs decay**k, timestamps without an event advance the clock and add nothing, and the
    weights are renormalized.
    """
    flags = np.asarray(events, float)
    counted = values.mul(flags, axis=0).assign(_n=flags)
    grouped = pd.concat([tx[[*keys, "Time"]], counted], axis=1).groupby(
        [*keys, "Time"], sort=True, observed=True)[list(counted)].sum()
    n = grouped.pop("_n")
    at_time = grouped.div(n, axis=0).where(n.gt(0))
    levels = list(range(len(keys)))
    if decay == 0:
        current = at_time.groupby(level=levels).ffill()
    else:
        current = at_time.groupby(level=levels).ewm(alpha=1 - decay, adjust=True, ignore_na=False).mean().droplevel(levels)
    before = current.groupby(level=levels).shift(1)
    index = pd.MultiIndex.from_frame(tx[[*keys, "Time"]])
    return before.reindex(index).fillna(0).reset_index(drop=True)


def histories(tx, eligible, fitting, quality_kc="standard"):
    """Every row's history on its standard: the student's strictly earlier pre-test and learning
    responses. Rows of a later stage read it and add nothing to it, so both post-tests read the
    record through the end of learning.

    ``tx`` is sorted by student and time; ``eligible`` marks the scored substantive errors and
    ``fitting`` the errors whose scores set each question's z-scale (``within_question_z``).
    Returns the history columns (the PFA counts and the opportunity, the kinds of failure, the
    recency columns and the six affinity terms), each row's standardized scores (zero unless it
    is an eligible error on a question with a z-score) and the scale's summary per measure.
    """
    events = tx["CF (Stage)"].isin(HISTORY_STAGES).to_numpy()
    eligible = eligible & events
    wrong = tx.Outcome.eq("0")
    increments = pd.DataFrame({"success": ~wrong, "failure": wrong, "eligible": eligible})
    for label in KINDS[1:]:
        increments[label] = wrong & tx.free_text & tx.classification.eq(label)
    increments = increments.astype(float).mul(events, axis=0)
    # An error whose question has too few scaled errors gets zero and is counted.
    scaling, scores = {}, pd.DataFrame(index=tx.index)
    within = within_question_z(tx[list(MEASURES.values())], tx["CF (Question ID)"], fitting)
    for name, column in MEASURES.items():
        z = within[column]
        if not (z.notna() & fitting).any():
            raise ValueError(f"No varying error scores to scale {name}")
        scaling[name] = {"support": Z_SUPPORT, "clip": Z_CLIP,
                         "questions": int((z.notna() & fitting).groupby(tx["CF (Question ID)"]).any().sum()),
                         "eligible_errors_without_z": int((eligible & z.isna()).sum()),
                         "training_errors_without_z": int((fitting & z.isna()).sum()),
                         "eligible_errors_clipped": int((eligible & z.abs().eq(Z_CLIP)).sum()), "n": int(fitting.sum())}
        scores[name] = np.where(eligible & z.notna(), z, 0)
    keys = [STUDENT, STANDARD]
    quality_keys = [STUDENT, STANDARD if quality_kc == "standard" else QGROUP]
    outcome = pd.DataFrame({"last_outcome": (~wrong).astype(float)})
    hist = pd.concat([prior_history(tx, increments, keys),
                      prior_recent(tx, outcome, events, keys),
                      prior_recent(tx, outcome, events, keys, RECENT_DECAY).rename(columns={"last_outcome": "recent_share"}),
                      prior_recent(tx, scores, eligible, quality_keys)], axis=1)
    if quality_kc != "standard":   # the term is zero exactly where this count is zero
        hist["eligible_qgroup"] = prior_history(tx, increments[["eligible"]], quality_keys).eligible
    hist["opportunity"] = hist.success + hist.failure
    hist["no_prior_response"] = hist.opportunity.eq(0).astype(float)
    return hist, scores, scaling


def prepare(tx, origin=8, quality_kc="standard", split="session", train_fraction=.7):
    """The learning targets with their histories, the split and the metadata.

    Returns the pre-test and learning rows (in each student's time order, with the design clock
    from ``encounters`` and each measure's standardized score as ``z:<measure>``), their history
    columns (``histories``, on the z-scale of the training-period errors), the training and test
    masks (both every learning row under ``split="course"``, whose folds ``main`` builds) and the
    metadata the report needs.
    """
    tx = tx[tx["CF (Stage)"].isin(HISTORY_STAGES)].copy()
    if not tx.Outcome.isin(["0", "1"]).all():
        raise ValueError("Every outcome must be 0 or 1")
    tx["Time"] = pd.to_datetime(tx.Time, errors="raise")
    if tx[STANDARD].eq("").any() or tx["Session Id"].eq("").any():
        raise ValueError("Missing standard or session identity")
    tx = tx.sort_values([STUDENT, "Time"], kind="stable").reset_index(drop=True)
    substantive = tx.Outcome.eq("0") & tx.free_text & tx.classification.eq("substantive_attempt")
    complete = np.isfinite(tx[list(MEASURES.values())].to_numpy(float)).all(axis=1)
    eligible = substantive & complete
    # The design clock: session order, condition and same-item repeats, from the shared loader.
    clock = encounters(tx).set_index("source_row")
    tx["session"] = clock.session.reindex(tx.index).fillna(0).astype(int)   # pre-tests come before session 1
    for column in ("condition", "spacing", "same_session_item_repeat"):
        tx[column] = clock[column].reindex(tx.index)
    tx["learning"] = tx["CF (Stage)"].eq("learning")
    # The split, on the targets: the student's own session order, one calendar date, or courses.
    if split == "session":
        train = tx.session.between(1, origin).to_numpy()
        test = tx.session.gt(origin).to_numpy()
        cutoff = f"session {origin}"
    elif split == "calendar":
        date = tx.loc[tx.learning, "Time"].quantile(train_fraction)
        train = (tx.learning & tx.Time.le(date)).to_numpy()
        test = (tx.learning & tx.Time.gt(date)).to_numpy()
        cutoff = str(date)
    else:
        train = test = tx.learning.to_numpy()   # every learning row is scored out of its course's fold
        cutoff = "leave one course out"
    if not train.any() or not test.any():
        raise ValueError("The split must leave both training and test targets")
    # The term's scale comes from the training-period eligible errors. Under the course split
    # every learning row is a training row, so a held-out course's questions are scaled on its
    # own errors: its outcomes are never read.
    hist, scores, scaling = histories(tx, eligible, eligible & train, quality_kc)
    for name in MEASURES:
        tx[f"z:{name}"] = scores[name].to_numpy()   # the standardized score itself, for permutation_null.py
    quality_keys = [STUDENT, STANDARD if quality_kc == "standard" else QGROUP]
    item_history = prior_history(tx, pd.DataFrame({"n": np.ones(len(tx))}), [STUDENT, "CF (Question ID)"]).n
    tx["earlier_item_attempt"] = item_history.gt(0)
    tx["eligible_error"] = eligible
    tx["prior_eligible_errors"] = (hist.eligible_qgroup if quality_kc != "standard" else hist.eligible).to_numpy()
    # Whether the last error fell in the target's own session; the pre-test counts as session 0.
    last_session = prior_recent(tx, pd.DataFrame({"s": tx.session + 1.0}), eligible, quality_keys).s
    tx["last_error_same_session"] = (tx.prior_eligible_errors.gt(0) & last_session.eq(tx.session + 1)).to_numpy()
    meta = {"split": split, "origin": origin if split == "session" else None, "cutoff": cutoff,
            "quality_kc": quality_kc, "train_rows": int(train.sum()), "test_rows": int(test.sum()),
            "eligible_errors": int(eligible.sum()),
            "substantive_errors_missing_scores": int((substantive & ~complete).sum()),
            "score_scaling": scaling}
    return tx, hist, train, test, meta


def make_design(tx, hist, train, student_effects, quality_kc="standard", base=()):
    """The ladder's designs, PFA + kinds and the affinity blocks, with vocabularies and scales
    from the training rows only. ``base`` names history columns that enter every model (the
    post-tests' lag). Returns ``{model: Design}``, ``{model: Block}`` and the column scales."""
    categorical = [STANDARD, "CF (Question Type)", "condition"]
    encoder = OneHotEncoder(handle_unknown="ignore", drop="first", dtype=float).fit(tx.loc[train, categorical])
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Found unknown categories")
        cats = encoder.transform(tx[categorical])
    groups = OneHotEncoder(handle_unknown="ignore", dtype=float).fit(tx.loc[train, [QGROUP]])
    blocks = [Block.build("intercept", np.ones((len(tx), 1)), ["intercept"], l2=RIDGE),
              Block.build("context", cats, list(encoder.get_feature_names_out()), l2=RIDGE),
              Block.build("qgroup", groups.transform(tx[[QGROUP]]), list(groups.get_feature_names_out()), l2=RIDGE_LEVELS)]
    if student_effects:
        enc = OneHotEncoder(handle_unknown="ignore", dtype=float).fit(tx.loc[train, [STUDENT]])
        blocks.append(Block.build("student", enc.transform(tx[[STUDENT]]), list(enc.get_feature_names_out()), l2=RIDGE_LEVELS))
    scales = hist.loc[train].std(ddof=0).replace(0, 1)
    if base:
        base = list(base)
        blocks.append(Block.build("base", (hist[base] / scales[base]).to_numpy(), base, l2=RIDGE))
    standards = OneHotEncoder(handle_unknown="ignore", dtype=float).fit(tx.loc[train, [STANDARD]])
    onehot = standards.transform(tx[[STANDARD]]).tocsr()

    def slopes(names):
        """Two blocks per set of counts: the count where the row is in each condition (the
        condition's offset, weak ridge) and the count in each standard's column (the standard's
        own rate, unit ridge), so a slope is the standard's rate plus the condition's offset."""
        cols = {f"{n}:{c}": np.where(tx.condition.eq(c), hist[n] / scales[n], 0.0) for n in names for c in CONDITIONS}
        per_kc = sp.hstack([sp.diags((hist[n] / scales[n]).to_numpy()) @ onehot for n in names]).tocsr()
        kc_names = [f"{n}:{k}" for n in names for k in standards.get_feature_names_out()]
        return (Block.build("slopes", pd.DataFrame(cols).to_numpy(), list(cols), l2=RIDGE),
                Block.build("slopes[kc]", per_kc, kc_names, l2=RIDGE_LEVELS))

    kinds = KINDS + (["eligible_qgroup"] if quality_kc != "standard" else [])
    kinds_block = Block.build("kinds", (hist[kinds] / scales[kinds]).to_numpy(), kinds, l2=RIDGE)
    recency_block = Block.build("recency", (hist[RECENCY] / scales[RECENCY]).to_numpy(), RECENCY, l2=RIDGE)
    designs = {"AFM": Design((*blocks, *slopes(["opportunity"]))),
               "PFA": Design((*blocks, *slopes(["success", "failure"])))}
    designs["PFA + recency"] = designs["PFA"].with_blocks(recency_block)
    designs[NO_RECENCY] = designs["PFA"].with_blocks(kinds_block)
    # The control's columns in the order PFA, kinds, recency: the same fit, to the last digit, as
    # the control of the sensitivity runs, which were made before the ladder was reordered.
    designs[CONTROL] = designs[NO_RECENCY].with_blocks(recency_block)
    # Each affinity column is named for its measure, so ``fit_variant`` finds the scale that
    # turns a coefficient back into one per question spread.
    extras = {}
    for name in MEASURES:
        z = (hist[name] / scales[name]).to_numpy()
        extras[name] = Block.build("quality", z[:, None], [name], l2=RIDGE)
        if "last_error_same_session" in tx:   # the learning targets; no test response has a same-session error
            same = tx.last_error_same_session.to_numpy()
            earlier = tx.prior_eligible_errors.gt(0).to_numpy() & ~same
            extras[name + BY_SESSION] = Block.build("quality", np.column_stack([z * same, z * earlier]),
                                                    [f"{name}: same session", f"{name}: earlier session"], l2=RIDGE)
    pair = ["Edit similarity", "Jev closeness"]
    extras[NESTED] = Block.build("quality", (hist[pair] / scales[pair]).to_numpy(), pair, l2=RIDGE)
    return designs, extras, scales


def clustered_se(X, w, l2, y, groups, columns):
    """Standard errors of some coefficients of a penalized logistic fit, clustered two ways: by
    each of the two groupings less their intersection (Cameron, Gelbach and Miller 2011), and
    never below the larger one-way error. ``groups`` holds two integer codes per row."""
    p = np.exp(-np.logaddexp(0, -(X @ w)))   # the logistic, without overflow
    H = (X.T @ sp.diags(p * (1 - p)) @ X).toarray() + np.diag(l2)
    pick = np.zeros((len(w), len(columns)))
    pick[columns, np.arange(len(columns))] = 1
    influence = (X @ np.linalg.solve(H, pick)) * (y - p)[:, None]
    a, b = groups
    variances = []
    for codes in (a, b, a * (b.max() + 1) + b):
        codes = pd.factorize(codes)[0]
        variances.append(np.array([(np.bincount(codes, weights=influence[:, j]) ** 2).sum()
                                   for j in range(len(columns))]))
    return np.sqrt(np.maximum(variances[0] + variances[1] - variances[2], np.maximum(variances[0], variances[1])))


def fit_one(design, y, train, test, groups):
    """Fit on the training rows and score the test rows. Returns the test predictions, each
    affinity column's estimate with its two-way clustered standard error (``groups``: the
    training rows' student and question-group codes; None skips them) and the diagnostics. The
    objective is convex, so a solve that stops short is resumed from where it stopped, twice,
    then handed to the other solver; the optimality check certifies whatever comes back."""
    fitted = design.take(np.flatnonzero(train))
    w0 = None
    for attempt, method in enumerate(("L-BFGS-B", "L-BFGS-B", "L-BFGS-B", "TNC"), 1):  # noqa: B007 -- reported with the fit
        fit = fit_logistic(fitted, y[train], method=method, tol=1e-14, max_fun=20000, w0=w0,
                           warn_not_converged=False, warn_separated=False)
        if fit.is_optimal:
            break
        w0 = fit.weights
    p_train = np.clip(fit.predict_proba(fitted), 1e-12, 1 - 1e-12)
    train_loss = float(-(y[train] * np.log(p_train) + (1 - y[train]) * np.log1p(-p_train)).mean())
    coef = fit.coefficients()
    quality = np.flatnonzero(coef.block.eq("quality").to_numpy())
    terms = {}
    if len(quality) and groups is not None:
        se = clustered_se(fitted.matrix, fit.weights, fitted.l2, y[train], groups, quality)
        terms = {coef.column.iloc[j]: (float(fit.weights[j]), float(s)) for j, s in zip(quality, se)}
    return (fit.predict_proba(design.take(np.flatnonzero(test))), terms,
            {"optimal": fit.is_optimal, "max_gradient": fit.max_free_gradient, "iterations": fit.n_iter,
             "attempts": attempt, "n_params": design.n_params, "train_log_loss": train_loss,
             "aic": fit.aic_unpenalized, "bic": fit.bic_unpenalized})


def resample(rows, draws, seed):
    """Pigeonhole bootstrap weights: each draw resamples the students and, independently, the
    question groups, and weighs a row by the product of its student's and its group's counts."""
    s, q = (pd.factorize(rows[c])[0] for c in (STUDENT, QGROUP))
    rng = np.random.default_rng(seed)
    ws, wq = (rng.multinomial(k.max() + 1, np.full(k.max() + 1, 1 / (k.max() + 1)), size=draws).astype(float)
              for k in (s, q))
    return s, q, ws, wq


def boot_mean(d, mask, weights):
    """The mean of d over the masked rows under each draw of ``resample``'s weights."""
    s, q, ws, wq = weights
    shape = (ws.shape[1], wq.shape[1])
    cells = [sp.csr_matrix((v, (s[mask], q[mask])), shape=shape) for v in (d[mask], np.ones(int(mask.sum())))]
    num, den = (((c.T @ ws.T).T * wq).sum(axis=1) for c in cells)
    with np.errstate(invalid="ignore", divide="ignore"):
        return num / den


def evaluate(predictions, tx, subsets, bootstrap, seed):
    """Held-out log loss and RMSE of every model against the model below it (``BELOW``: the rung
    below, PFA for PFA + kinds, PFA + kinds for a measure without recency) or the control, on each
    of ``subsets`` (name -> row mask); the direct-minus-indirect decomposition, in log loss; and the
    paired measure contrasts, all as paired bootstraps of per-response losses over students and
    question groups."""
    y = tx.Outcome.eq("1").to_numpy(float)
    losses = {m: -(y * np.log(np.clip(p, 1e-12, 1 - 1e-12)) + (1 - y) * np.log1p(-np.clip(p, 1e-12, 1 - 1e-12)))
              for m, p in predictions.items()}
    squares = {m: (p - y) ** 2 for m, p in predictions.items()}
    weights = resample(tx, bootstrap, seed)

    def compare(a, b, mask, rmse):
        """Model a against model b on the masked rows: the change in log loss and in RMSE, each with
        its interval (``rmse``: every model's RMSE under each draw)."""
        d = losses[a] - losses[b]
        lower, upper = np.nanquantile(boot_mean(d, mask, weights), [.025, .975])
        r_lower, r_upper = np.nanquantile(rmse[a] - rmse[b], [.025, .975])
        return {"delta_log_loss": d[mask].mean(), "delta_ci_low": lower, "delta_ci_high": upper,
                "delta_rmse": np.sqrt(squares[a][mask].mean()) - np.sqrt(squares[b][mask].mean()),
                "rmse_ci_low": r_lower, "rmse_ci_high": r_upper}

    rows = []
    for group, mask in subsets.items():
        if not mask.any():
            continue
        students = int(tx.loc[mask, STUDENT].nunique())
        rmse = {m: np.sqrt(boot_mean(s, mask, weights)) for m, s in squares.items()}
        for model, p in predictions.items():
            below = BELOW.get(model, NO_RECENCY if model.endswith(WITHOUT_RECENCY) else CONTROL)
            if below not in losses:
                continue
            rows.append({"subset": group, "model": model, "against": below, "n": int(mask.sum()), "students": students,
                         "log_loss": losses[model][mask].mean(), "rmse": np.sqrt(squares[model][mask].mean()),
                         **compare(model, below, mask, rmse),
                         "auc": roc_auc_score(y[mask], p[mask]) if len(np.unique(y[mask])) == 2 else np.nan})
    # active minus zero: the term's direct contribution against the indirect one, paired. The
    # term is zero without a prior scored error, so those rows move only through the
    # re-estimated coefficients.
    active, zero = subsets.get("with_prior_scored_error"), subsets.get("no_prior_scored_error")
    if active is not None and zero is not None and active.any() and zero.any():
        for model in predictions:
            if model in LADDER or model == NO_RECENCY or model.endswith(WITHOUT_RECENCY):
                continue
            d = losses[model] - losses[CONTROL]
            lower, upper = np.nanquantile(boot_mean(d, active, weights) - boot_mean(d, zero, weights), [.025, .975])
            rows.append({"subset": "active_minus_zero", "model": model, "against": CONTROL, "n": int(active.sum()),
                         "students": int(tx[STUDENT].nunique()), "delta_log_loss": d[active].mean() - d[zero].mean(),
                         "delta_ci_low": lower, "delta_ci_high": upper})
    everything = np.ones(len(y), bool)
    rmse = {m: np.sqrt(boot_mean(squares[m], everything, weights)) for pair in PAIRED for m in pair if m in squares}
    for a, b in PAIRED:
        if a in predictions and b in predictions:
            rows.append({"subset": "paired", "model": f"{a} minus {b}", "against": b, "n": len(y),
                         "students": int(tx[STUDENT].nunique()), **compare(a, b, everything, rmse)})
    return pd.DataFrame(rows)


def fit_variant(tx, hist, folds, names, student_effects, n_jobs, quality_kc="standard", base=(), terms=True):
    """Every named model of one variant, fitted on each fold's training rows and scored on its
    test rows. ``folds`` holds (training mask, test mask, label) triples: one split, the courses,
    or ``retention.py``'s folds. Returns the predictions assembled over the folds' test rows (NaN
    elsewhere; none for the by-session models, which exist for their terms), the fit diagnostics,
    each affinity coefficient per question spread with its two-way clustered interval when
    ``terms``, and the last fold's column scales."""
    y = tx.Outcome.astype(float).to_numpy()
    predictions = {name: np.full(len(tx), np.nan) for name in names if not name.endswith(BY_SESSION)}
    diagnostics, found = [], []
    for fold_train, fold_test, label in folds:
        designs, extras, scales = make_design(tx, hist, fold_train, student_effects, quality_kc, base)
        groups = [pd.factorize(tx.loc[fold_train, c])[0] for c in (STUDENT, QGROUP)] if terms else None
        jobs = [designs[name] if name in designs
                else designs[NO_RECENCY].with_blocks(extras[name.removesuffix(WITHOUT_RECENCY)]) if name.endswith(WITHOUT_RECENCY)
                else designs[CONTROL].with_blocks(extras[name]) for name in names]
        # The without-recency models exist for their held-out loss; their terms are not reported.
        fitted = dict(zip(names, Parallel(n_jobs=n_jobs)(
            delayed(fit_one)(design, y, fold_train, fold_test, None if name.endswith(WITHOUT_RECENCY) else groups)
            for name, design in zip(names, jobs))))
        for name in names:
            p, estimates, diag = fitted[name]
            if not diag["optimal"]:
                raise RuntimeError(f"{name} ({label or 'single split'}): gradient {diag['max_gradient']}; run incomplete")
            if name in predictions:
                predictions[name][fold_test] = p
            diagnostics.append({"model": name, "fold": label, "train_rows": int(fold_train.sum()),
                                "test_rows": int(fold_test.sum()), **diag})
            for column, (estimate, se) in estimates.items():
                scale = scales[column.split(": ")[0]]   # per question spread
                found.append({"model": name, "term": column, "coefficient": estimate / scale, "se": se / scale,
                              "low": (estimate - 1.96 * se) / scale, "high": (estimate + 1.96 * se) / scale})
        print(f"  {label or 'single split'}: {len(names)} fits optimal, largest gradient "
              f"{max(fitted[n][2]['max_gradient'] for n in names):.3g}", flush=True)
    return predictions, diagnostics, pd.DataFrame(found), scales


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS)
    p.add_argument("--name", required=True)
    p.add_argument("--labels", type=Path, help=LABELS_HELP)
    p.add_argument("--origin", type=int, default=8, help="the last training session (session split)")
    p.add_argument("--split", choices=["session", "calendar", "course"], default="session")
    p.add_argument("--train-fraction", type=float, default=.7, help="calendar split only")
    p.add_argument("--quality-kc", choices=["standard", "qgroup"], default="standard")
    p.add_argument("--bootstrap", type=int, default=2000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--n-jobs", type=int, default=1, help="worker processes for the model fits; -1 for every core")
    args = p.parse_args()
    if not 0 < args.train_fraction < 1 or args.bootstrap < 1 or not 1 <= args.origin <= 11:
        p.error("Invalid split, bootstrap count or origin")
    if Path(args.name).name != args.name or args.name in (".", ".."):
        p.error("Run name must be one directory name")
    out = args.root / "part3" / args.name
    if out.exists():
        p.error(f"Run exists: {out}; choose a new name")
    tx = load_observations(args.root, args.labels)
    labels, classification = load_labels(args.root, args.labels)
    tx, hist, train, test, meta = prepare(tx, args.origin, args.quality_kc, args.split, args.train_fraction)
    out.mkdir(parents=True)
    labels.to_parquet(out / "classification_labels.parquet", index=False)
    meta.update({"configuration": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                 "classifier": classification, "status": "running", "inputs": {},
                 "model": "student (variant) + standard + question group (ridge) + format + condition intercepts; "
                          "slopes per standard (ridge) plus condition; ladder AFM -> PFA -> PFA + recency -> "
                          "PFA + recency + kinds (the control) -> + the last error's affinity; each measure also on "
                          "PFA + kinds, without recency"})
    inputs = [TX_PATH, args.root / "input/candidates.parquet", Path(__file__),
              Path(classification["path"]) / "labels.parquet", Path(__file__).parents[1] / "shared" / "observations.py"]
    inputs += sorted((args.root / frame.SCORES).glob("*/*.parquet"))
    for path in inputs:
        meta["inputs"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    test_tx = tx.loc[test].reset_index(drop=True)
    prediction_table = test_tx[[STUDENT, "Time", "CF (Question ID)", QGROUP, "session", "condition", "spacing",
                                "same_session_item_repeat", "earlier_item_attempt", "last_error_same_session",
                                "Outcome", "prior_eligible_errors"]].copy()
    # Subsets fixed by the model's structure and the study's design, not by the results: the term
    # is zero without a prior scored error; massed rows are minutes after feedback, spaced rows
    # sessions; an item repeat meets the same question again.
    repeat = test_tx.same_session_item_repeat.eq(True).to_numpy()
    subsets = {"all": np.ones(len(test_tx), bool),
               "with_prior_scored_error": test_tx.prior_eligible_errors.gt(0).to_numpy(),
               "no_prior_scored_error": test_tx.prior_eligible_errors.eq(0).to_numpy(),
               "massed": test_tx.spacing.eq("massed").to_numpy(), "spaced": test_tx.spacing.eq("spaced").to_numpy(),
               "same_session_item_repeat": repeat,
               "later_session_item_repeat": test_tx.earlier_item_attempt.to_numpy() & ~repeat,
               "first_item_attempt": (~test_tx.earlier_item_attempt).to_numpy()}
    if args.split == "course":
        courses = sorted(tx["Level (Course)"].unique())
        folds = [(train & ~tx["Level (Course)"].eq(c).to_numpy(), test & tx["Level (Course)"].eq(c).to_numpy(), c)
                 for c in courses]
        names = [*LADDER, *MEASURES, NESTED]
    else:
        courses = None
        folds = [(train, test, None)]
        names = [*LADDER, NO_RECENCY, *MEASURES, NESTED, *(m + WITHOUT_RECENCY for m in MEASURES),
                 *(m + BY_SESSION for m in MEASURES)]
    all_metrics, fits, all_terms = [], [], []
    for student_effects in ([False] if courses else [False, True]):
        variant = "student_effects" if student_effects else "pooled"
        print(f"{variant}:", flush=True)
        predictions, diagnostics, terms, scales = fit_variant(tx, hist, folds, names, student_effects, args.n_jobs,
                                                              args.quality_kc, terms=not courses)
        predictions = {name: p[test] for name, p in predictions.items()}
        for name, p_test in predictions.items():
            prediction_table[variant + ":" + name] = p_test
        fits += [{"variant": variant, **d} for d in diagnostics]
        all_terms.append(terms.assign(variant=variant))
        all_metrics.append(evaluate(predictions, test_tx, subsets, args.bootstrap, args.seed).assign(variant=variant))
        if not courses:
            meta.setdefault("feature_scales", {})[variant] = scales.to_dict()
    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(out / "metrics.csv", index=False)
    fits = pd.DataFrame(fits)
    fits.to_csv(out / "fits.csv", index=False)
    terms = pd.concat(all_terms, ignore_index=True)
    terms.to_csv(out / "terms.csv", index=False)
    prediction_table.to_parquet(out / "predictions.parquet", index=False)
    meta["unseen_test_standards"] = int((~test_tx[STANDARD].isin(tx.loc[train, STANDARD])).sum())
    meta["unseen_test_students"] = int((~test_tx[STUDENT].isin(tx.loc[train, STUDENT])).sum())
    meta["test_students"] = int(test_tx[STUDENT].nunique())
    meta["status"] = "complete"
    (out / "manifest.json").write_text(json.dumps(meta, indent=2))
    write_report(out, meta, metrics, fits, terms, args, classification)
    print(out / "report.md")


def write_report(out, meta, metrics, fits, terms, args, classification):
    """The run's report: the ladder, the measures on every subset, the decompositions, the
    affinity coefficients and the in-sample criteria."""
    shown = ["model", "against", "log_loss", "delta_log_loss", "delta_ci_low", "delta_ci_high",
             "rmse", "delta_rmse", "rmse_ci_low", "rmse_ci_high", "auc"]
    split_text = {
        "session": f"Sessions 1 to {args.origin} of every student train; their later learning sessions test. "
                   "Parameters, z-score scales, feature scales and vocabularies are frozen at the origin; "
                   "the test rows' histories include the test outcomes already observed, so this is a sequential "
                   "forecast, not a fixed-origin forecast of the whole future.",
        "calendar": f"One date, the {args.train_fraction:.0%} quantile of learning timestamps, splits the export: "
                    "the case a deployed system faces, in which courses that started later are mostly test and "
                    "courses that started earlier mostly training.",
        "course": "Each course is held out in turn and its learning responses scored by a model fitted on the "
                  "other twelve; pooled variant only, since a held-out course's students are all unseen. The "
                  "z-score scales come from every learning error, so a held-out course's questions are scaled "
                  "on its own errors, whose outcomes are never read."}[args.split]
    jev = meta["score_scaling"]["Jev closeness"]
    lines = [f"# Part 3: forecasting the next learning response ({classification['set']})", "",
             f"Split: **{args.split}** ({meta['cutoff']}). Training targets {meta['train_rows']:,}, test targets "
             f"{meta['test_rows']:,} from {meta['test_students']:,} students; test rows with unseen standards "
             f"{meta['unseen_test_standards']}, unseen students {meta['unseen_test_students']}. Affinity term keyed to "
             f"the **{args.quality_kc}**. Eligible errors {meta['eligible_errors']:,}; substantive errors missing a "
             f"score {meta['substantive_errors_missing_scores']}. The term is the within-question z-score, each "
             f"question's mean and spread over its training-period eligible errors ({jev['questions']:,} questions "
             f"with a spread; {jev['eligible_errors_without_z']:,} eligible errors on questions without one enter as "
             f"zero; support {Z_SUPPORT}, winsorized at ±{Z_CLIP:g}).", "",
             split_text, "",
             "Every model has standard, ridge question-group, format and condition intercepts (and ridge student "
             "intercepts in the student-effects variant), and every count's slope is the standard's ridge rate plus "
             "the condition's offset. The ladder: **AFM** counts the prior responses on the standard (Part 2's model "
             "without the design's controls, with the pre-test counted in T), **PFA** splits them into successes and "
             "failures, **PFA + recency** adds the last outcome on the standard, the share correct with a response k "
             f"opportunities back weighted {RECENT_DECAY:g}^k, and whether there was any prior response, and "
             "**PFA + recency + kinds** adds the free-text failures by kind (scored substantive errors, explicit "
             "non-answers, blanks, uninterpretable); it is the control. The first three rungs read only the "
             "grades, the kinds read the response-category labels. Each measure then adds the z-score of the "
             "student's most recent prior substantive error, zero where there is none. Histories count strictly "
             "earlier responses on the standard, the pre-test included; simultaneous responses never see one "
             f"another. Ridge {RIDGE} on the ordinary columns after training feature scaling, {RIDGE_LEVELS} on the "
             "question-group, student and per-standard slope blocks.", "",
             f"Negative deltas (log loss, RMSE) favour the model named first. Intervals are paired percentile bootstraps "
             f"({args.bootstrap} draws) that resample students and question groups together, conditional on the "
             "fitted models, pointwise and unadjusted for the six comparisons. Each rung is compared with the rung "
             f"below it (AFM with the control), each measure with the control, and `{NO_RECENCY}`, the control "
             "without the recency block, with PFA.", ""]
    for variant in metrics.variant.unique():
        m = metrics[metrics.variant.eq(variant)]
        lines += [f"## {variant}", "", "**The ladder**, all test responses:", "",
                  m[m.subset.eq("all") & m.model.isin([*LADDER, NO_RECENCY])][shown].to_markdown(index=False, floatfmt=".6f"), ""]
        for subset in m.subset.unique():
            if subset in ("active_minus_zero", "paired"):
                continue
            sel = m[m.subset.eq(subset) & ~m.model.isin([*LADDER[:-1], NO_RECENCY]) & ~m.model.str.endswith(WITHOUT_RECENCY)]
            if len(sel):
                lines += [f"**{subset}**: {int(sel.n.iloc[0]):,} responses from {int(sel.students.iloc[0]):,} students.", "",
                          sel[shown].to_markdown(index=False, floatfmt=".6f"), ""]
        sel = m[m.subset.eq("active_minus_zero")]
        if len(sel):
            lines += ["**active_minus_zero**: the with-prior-error delta minus the no-prior-error delta, paired over "
                      "the same resampled students and question groups. The term is zero on the second group, so its "
                      "movement is the re-estimated coefficients; the contrast separates the term's direct "
                      "contribution from that. It decomposes a gain, it does not test one.", "",
                      sel[["model", "delta_log_loss", "delta_ci_low", "delta_ci_high"]].to_markdown(index=False, floatfmt=".6f"), ""]
        without = m[m.subset.eq("all") & m.model.str.endswith(WITHOUT_RECENCY)].copy()
        if len(without):
            without["measure"] = without.model.str.removesuffix(WITHOUT_RECENCY)
            against = m[m.subset.eq("all")].set_index("model").delta_log_loss
            without["with recency"] = against.reindex(without.measure).to_numpy()
            without["kept"] = without["with recency"] / without.delta_log_loss
            lines += [f"**without the recency terms**: each measure added to `{NO_RECENCY}` instead of the control, "
                      "all test responses; `with recency` is the same measure's delta against the control above, and "
                      "`kept` the share of the gain that survives the recency terms.", "",
                      without.rename(columns={"delta_log_loss": "without recency"})
                      [["measure", "without recency", "delta_ci_low", "delta_ci_high", "with recency", "kept"]]
                      .to_markdown(index=False, floatfmt=(".6f", ".6f", ".6f", ".6f", ".6f", ".2f")), ""]
        sel = m[m.subset.eq("paired")]
        if len(sel):
            lines += ["**paired contrasts** on all test responses, the first model's held-out log loss (and RMSE) minus "
                      f"the second's. `{NESTED}` carries both terms, so its contrast against each single term asks "
                      "whether the other adds anything after it.", "",
                      sel[["model", "delta_log_loss", "delta_ci_low", "delta_ci_high", "delta_rmse", "rmse_ci_low",
                           "rmse_ci_high"]].to_markdown(index=False, floatfmt=".6f"), ""]
        t = terms[terms.variant.eq(variant)] if len(terms) else terms
        if len(t):
            cells = t.assign(cell=[f"{c:+.3f} [{lo:+.3f}, {hi:+.3f}]" for c, lo, hi in zip(t.coefficient, t.low, t.high)])
            single = cells[cells.model.isin(list(MEASURES))].set_index("term").cell.rename("every last error")
            split = cells[cells.model.str.endswith(BY_SESSION)]
            split = split.assign(measure=split.term.str.split(": ").str[0], where=split.term.str.split(": ").str[1])
            table = pd.concat([single, split.pivot(index="measure", columns="where", values="cell")
                               [["same session", "earlier session"]]], axis=1)
            lines += ["**The affinity coefficients**: the change in the log-odds of a correct next response per question "
                      "spread of the last error's z-score, fitted on the training rows, with 95% intervals clustered "
                      "by students and by question groups; split by whether the last error fell in the target's own "
                      "session (minutes earlier, on a massed standard) or an earlier one (days earlier).", "",
                      table.reindex(list(MEASURES)).to_markdown(), ""]
    pooled = fits[fits.variant.eq("pooled") & fits.fold.isna() & ~fits.model.str.endswith(BY_SESSION)
                  & ~fits.model.str.endswith(WITHOUT_RECENCY)]
    if len(pooled):
        pooled = pooled[["model", "n_params", "train_log_loss", "aic", "bic"]].copy()
        control = pooled[pooled.model.eq(CONTROL)].iloc[0]
        pooled["delta_aic_vs_control"] = control.aic - pooled.aic
        pooled["delta_bic_vs_control"] = control.bic - pooled.bic
        lines += ["## In-sample criteria, pooled models", "",
                  f"Training log loss, AIC and BIC on the {meta['train_rows']:,} training rows, unpenalized "
                  "log-likelihood at the fitted coefficients. The parameter count is every column, including the "
                  "ridge question-group block that every model shares, so the deltas between models are what an "
                  "ordinary AIC would give (one column per added term) while the levels are not. Positive deltas "
                  "favour the model over the control.", "",
                  pooled.to_markdown(index=False, floatfmt=(".0f", ".0f", ".6f", ".1f", ".1f", ".1f", ".1f")), ""]
    lines += ["## Reading", "",
              "This forecasts the next learning response, which follows feedback and, in the massed conditions, "
              "repeats the item minutes later; it is not a learning effect. The massed and spaced subsets, the "
              "same-session and later-session repeats, and the coefficients split by the last error's session say "
              "where a gain is earned. `retention.py` runs the same ladder at the post-tests, which no feedback "
              "precedes. `permutation_null.py` on this run says what a column of this shape earns with its scores "
              "shuffled."]
    (out / "report.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
