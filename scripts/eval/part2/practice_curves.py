"""Part 2: how response affinity changes with practice, on the source study's design.

The study practised each standard twelve times: once per session over twelve sessions
(spaced) or all within one session (massed), on one question group repeated twelve times
(low variability) or four question groups three times each (high). The opportunity T is the
student's trial on the standard, 1 to 12 in every condition. Each outcome gets one additive
factors model over the four conditions at once:

    mu = theta_i + beta_k + omega_q + phi_f + kappa_c + tau_s + pi_p + gamma_k T + delta_c log T

intercepts for the student, the standard, the question group inside its standard (ridge), the
format, the condition, the session of the study and the item's position in its session; each
standard's own trend in T (ridge); and each condition's curve on log T, the log-opportunity
term of logistic knowledge tracing. For a spaced standard the T-th trial falls in the student's
T-th session, so the session intercepts take the drift over the course out of the spaced
curves; the massed standards identify them, since the schedule placed one in every session.
For a massed standard the T-th trial is the T-th massed item of its session, so the position
intercepts take the fatigue within a session out of the massed curves; the spaced items
identify them, since they sit at random positions and their T does not change within a session.

Correctness is fitted on every free-text response (logistic), the explicit non-answer
probability on the incorrect non-blank ones (logistic), and each measure's within-question
z-score on the substantive errors (linear). Every run also fits seven variants that each change
one thing in the model (VARIANTS).

Run: python scripts/eval/part2/practice_curves.py [results] --name <run> [--labels DIR]
A named run is immutable; choose a new name for another configuration.
"""

import argparse
import hashlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from leapfit import fit_logistic
from leapfit.design import Block, Design
from scipy.sparse.linalg import splu
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).parents[2] / "prepare"))   # scripts/prepare/: the frame and the labels
sys.path.insert(0, str(Path(__file__).parents[1] / "shared"))   # scripts/eval/shared/: the loader, the measures, the design clock
import build_frames as frame
from classify_responses import LABELS_HELP, load_labels
from observations import (
    CONDITIONS,
    DESIGN_REPETITIONS,
    MEASURES,
    TX_PATH,
    Z_CLIP,
    Z_SUPPORT,
    encounters,
    load_observations,
    within_question_z,
)

STUDENT, STANDARD, QGROUP, QUESTION = "Anon Student Id", "CF (Topic Text)", "CF (Question Group)", "CF (Question ID)"
SHARED = Path(__file__).parents[1] / "shared" / "observations.py"
RIDGE, RIDGE_LEVELS = .001, 1.0   # every intercept and curve; the two many-level blocks (question groups, standards' trends)
OUTCOMES = [("Correctness", "logistic"), ("Explicit non-answer", "logistic"),
            *((f"{m} z-score", "linear") for m in MEASURES)]
MODEL = ("mu = theta_i + beta_k + omega_q (ridge) + phi_f + kappa_c + tau_s (session of the study) "
         "+ pi_p (position in the session) + gamma_k T (ridge) + delta_c log T")
MAIN = {"shape": "log", "session": "study", "position": True, "kc": "standard", "curves": "condition", "sample": "all"}
VARIANTS = {   # each changes one thing in the main model
    "main": {},
    "line": {"shape": "line"},                   # a straight line in T: the shape comparison
    "categorical": {"shape": "categorical"},     # an intercept for every condition and trial: the shape check
    "student-session": {"session": "student"},   # one intercept per student and session instead of per session of the study
    "analytic sample": {"sample": "analytic"},   # the students with all four stages and a trial in every condition
    "question group": {"kc": "qgroup"},          # the question group as the knowledge component, its repetition as T
    "course curves": {"curves": "course"},       # the condition curves by course
    "unadjusted": {"shape": "line", "session": None, "position": False},   # the earlier model, on the study's clock alone
}


def fit_mean(X, y, family, l2):
    """Penalised fit of a linear or logistic mean. Returns the coefficients, the factorised
    Hessian of the penalised objective at the optimum, the Newton iterations and the largest
    gradient left. ``l2`` is one ridge per column."""
    X, y = sp.csr_matrix(X), np.asarray(y, dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(X.data).all():
        raise ValueError("Nonfinite model inputs")
    if family == "logistic" and ((y < 0) | (y > 1)).any():
        raise ValueError("Logistic responses must lie in [0, 1]")
    penalty = sp.diags(l2, format="csc")
    if family == "linear":
        H = splu((X.T @ X).tocsc() + penalty)
        beta = H.solve(np.asarray(X.T @ y))
        return beta, H, 1, float(np.abs(np.asarray(X.T @ (X @ beta - y)) + l2 * beta).max())
    beta = np.zeros(X.shape[1])
    for iterations in range(1, 81):  # noqa: B007 -- reported with the fit
        z = X @ beta
        p = expit(z)
        gradient = np.asarray(X.T @ (p - y)) + l2 * beta
        if np.abs(gradient).max() < 1e-6:
            break
        H = splu((X.T @ X.multiply((p * (1 - p))[:, None])).tocsc() + penalty)
        direction = H.solve(-gradient)
        if -(gradient @ direction) < 1e-10:   # the Newton decrement: nothing left to gain
            break
        objective = np.logaddexp(0, z).sum() - y @ z + (l2 * beta) @ beta / 2
        step = 1.0
        while step >= 1e-9:   # backtracking line search
            candidate = beta + step * direction
            new_z = X @ candidate
            if (np.logaddexp(0, new_z).sum() - y @ new_z + (l2 * candidate) @ candidate / 2
                    <= objective + 1e-4 * step * (gradient @ direction)):
                beta = candidate
                break
            step /= 2
        else:
            raise RuntimeError("Newton line search failed")
    else:
        raise RuntimeError(f"No convergence: max gradient {np.abs(gradient).max()}")
    if np.abs(gradient).max() >= 1e-4:   # the decrement rule may stop a little above 1e-6; far above is a failure
        raise RuntimeError(f"Gradient check failed: {np.abs(gradient).max()}")
    p = expit(X @ beta)
    return beta, splu((X.T @ X.multiply((p * (1 - p))[:, None])).tocsc() + penalty), iterations, float(np.abs(gradient).max())


def clustered_covariance(X, residual, H, G, *clusters):
    """Sandwich covariance of the contrasts whose gradients are the columns of ``G``, clustered
    by one array of labels, or by two with their intersection taken out once (two-way)."""
    influence = np.asarray(X @ H.solve(G)) * residual[:, None]
    terms = [(c, 1) for c in clusters] + ([(pd.MultiIndex.from_arrays(clusters), -1)] if len(clusters) == 2 else [])
    covariance = np.zeros((G.shape[1], G.shape[1]))
    for labels, sign in terms:
        codes, levels = pd.factorize(labels)
        grouped = np.zeros((len(levels), G.shape[1]))
        np.add.at(grouped, codes, influence)
        covariance += sign * grouped.T @ grouped
    return covariance


def learning_rows(root, labels=None):
    """The learning rows on the study's clock, with every measure's within-question z-score.

    Rows past a standard's twelfth trial (students assigned a standard twice) are left out. The
    measures carry their paper names, and a substantive error's z-score is taken against its
    question's substantive errors during learning (``within_question_z``). ``analytic`` marks
    the source study's analytic sample: the students with a pre-test, learning, a post-test and
    a delayed post-test and with a trial in every condition. Returns the transaction table of
    every stage as well, for the checks that read the post-tests.
    """
    tx = load_observations(root, labels)
    d = encounters(tx).rename(columns={column: name for name, column in MEASURES.items()})
    beyond = int(d.trial.gt(12).sum())
    d = d[d.trial.le(12)].reset_index(drop=True)
    if d.study_session.isna().any():
        raise ValueError("Learning rows without an assignment day")
    errors = d.category.eq("substantive_error")
    z = within_question_z(d.loc[errors, list(MEASURES)], d.loc[errors, "qid"], np.ones(int(errors.sum()), bool))
    for name in MEASURES:
        d[f"{name} z-score"] = z[name]
    stages = tx.groupby(STUDENT)["CF (Stage)"].agg(set)
    complete = stages.map(lambda s: {"pre-test", "learning", "post-test", "post-post-test"} <= s)
    d["analytic"] = d[STUDENT].map(complete) & d.groupby(STUDENT).condition.transform("nunique").eq(4)
    d.attrs.update(tx.attrs, rows_beyond_design=beyond)
    return tx, d


def fit(s, outcome, family, spec, check=False):
    """One outcome under one variant of the model (``spec``; see ``VARIANTS``).

    Returns the adjusted curve of each condition at every opportunity, the contrasts from the
    first trial, the fit summary and the session and position intercepts. A curve averages the
    model's prediction over the condition's own rows with the opportunity replaced; each row
    keeps its student, question, session and position, so only the opportunity moves the curve.
    ``check`` refits a logistic outcome with LeapFit's own solver and records how far apart
    the two condition curves are.
    """
    kc, clock = (QGROUP, "repetition") if spec["kc"] == "qgroup" else (STANDARD, "trial")
    keep = np.isfinite(s[outcome].to_numpy(float))
    if spec["sample"] == "analytic":
        keep &= s.analytic.to_numpy(bool)
    if spec["kc"] == "qgroup":   # past the design's repetitions of the question group: students assigned it twice
        keep &= s.repetition.le(s.variability.map(DESIGN_REPETITIONS)).to_numpy()
    s = s.loc[keep].reset_index(drop=True)
    y, T, n = s[outcome].to_numpy(float), s[clock].to_numpy(float), len(s)
    rows = np.arange(n)

    def indicators(name, labels, l2=RIDGE):
        codes, levels = pd.factorize(labels, sort=True)
        return Block.build(name, sp.csr_matrix((np.ones(n), (rows, codes)), shape=(n, len(levels))),
                           [str(v) for v in levels], l2=l2)

    blocks = [indicators("student", s[STUDENT]), indicators("knowledge component", s[kc]),
              indicators("format", s["CF (Question Type)"]), indicators("condition", s.condition)]
    if spec["session"] == "study":
        blocks.append(indicators("session", s.study_session))
    elif spec["session"] == "student":
        blocks.append(indicators("student session", s[STUDENT] + " | " + s["Session Id"]))
    if spec["position"]:
        blocks.append(indicators("position", s.position))
    if spec["kc"] == "standard":   # the question group inside its standard; on the question-group clock it is the KC
        blocks.append(indicators("question group", s[QGROUP], RIDGE_LEVELS))
    fixed = sp.hstack([b.matrix for b in blocks], format="csr")
    kc_codes, kc_levels = pd.factorize(s[kc], sort=True)
    group = s.condition if spec["curves"] == "condition" else s["Level (Course)"] + " | " + s.condition
    g_codes, g_levels = pd.factorize(group, sort=True)
    width = 12 if spec["shape"] == "categorical" else 1

    def timed(idx, t):
        """The standards' trends and the condition curves for rows ``idx`` at opportunities ``t``."""
        r = np.arange(len(idx))
        trend = sp.csr_matrix((t, (r, kc_codes[idx])), shape=(len(idx), len(kc_levels)))
        if spec["shape"] == "categorical":
            curve = sp.csr_matrix((np.ones(len(idx)), (r, g_codes[idx] * width + t.astype(int) - 1)),
                                  shape=(len(idx), len(g_levels) * width))
        else:
            curve = sp.csr_matrix((np.log(t) if spec["shape"] == "log" else t, (r, g_codes[idx])),
                                  shape=(len(idx), len(g_levels)))
        return trend, curve

    trend, curve = timed(rows, T)
    curve_columns = ([f"{g} | T={t}" for g in g_levels for t in range(1, 13)] if width == 12 else [str(g) for g in g_levels])
    design = Design((*blocks, Block.build("trend", trend, [str(v) for v in kc_levels], l2=RIDGE_LEVELS),
                     Block.build("curve", curve, curve_columns, l2=RIDGE)))
    X = design.matrix
    beta, H, iterations, max_gradient = fit_mean(X, y, family, design.l2)
    eta = X @ beta
    fitted = eta if family == "linear" else expit(eta)

    curves, gradients = [], []
    for c in CONDITIONS:
        m = np.flatnonzero(s.condition.eq(c).to_numpy())
        for op in range(1, int(T[m].max()) + 1):
            Xo = sp.hstack([fixed[m], *timed(m, np.full(len(m), float(op)))], format="csr")
            e = Xo @ beta
            p = e if family == "linear" else expit(e)
            w = np.ones(len(m)) if family == "linear" else p * (1 - p)
            gradients.append(np.asarray(Xo.T @ w).ravel() / len(m))
            seen = m[T[m] == op]
            curves.append({"condition": c, "opportunity": op, "adjusted_mean": float(p.mean()),
                           "observed_mean": float(y[seen].mean()) if len(seen) else np.nan,
                           "observed_n": len(seen), "observed_students": s.loc[seen, STUDENT].nunique()})
    G = np.column_stack(gradients)
    residual = y - fitted
    covariances = {"": clustered_covariance(X, residual, H, G, s[STUDENT].to_numpy(), s[QUESTION].to_numpy()),
                   "_class": clustered_covariance(X, residual, H, G, s["Class"].to_numpy())}

    def half_width(V, i, j=None):
        var = V[i, i] if j is None else V[i, i] + V[j, j] - 2 * V[i, j]
        return 1.96 * np.sqrt(max(var, 0)) if var >= -1e-12 else np.nan   # a negative two-way variance gives no interval

    for k, row in enumerate(curves):
        h = half_width(covariances[""], k)
        low, high = row["adjusted_mean"] - h, row["adjusted_mean"] + h
        row["low"], row["high"] = (low, high) if family == "linear" else (max(low, 0), min(high, 1))
    index = {(r["condition"], r["opportunity"]): k for k, r in enumerate(curves)}
    effects = []
    for c in CONDITIONS:
        i, last = index[(c, 1)], max(op for cc, op in index if cc == c)
        for op in sorted({2, 3, last}):
            j = index[(c, op)]
            change = curves[j]["adjusted_mean"] - curves[i]["adjusted_mean"]
            row = {"condition": c, "from": 1, "to": op, "start": curves[i]["adjusted_mean"],
                   "end": curves[j]["adjusted_mean"], "change": change}
            for suffix, V in covariances.items():
                h = half_width(V, i, j)
                row[f"low{suffix}"], row[f"high{suffix}"] = change - h, change + h
            effects.append(row)
    if family == "linear":
        statistic = n * np.log(np.mean(residual ** 2))
    else:
        q = np.clip(fitted, 1e-12, 1 - 1e-12)
        statistic = -2 * np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))
    summary = {"family": family, "rows": n, "students": s[STUDENT].nunique(), "parameters": X.shape[1],
               "iterations": iterations, "max_gradient": max_gradient,
               "fit": statistic, "fit_measure": "n log(RSS/n)" if family == "linear" else "deviance"}
    slices = design.slices()
    if check and family == "logistic":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            other = fit_logistic(design, y, method="TNC", warn_not_converged=False, warn_separated=False)
        summary["leapfit_curve_difference"] = float(np.abs(other.weights[slices["curve"]] - beta[slices["curve"]]).max())
    intercepts = [{"term": b.name, "level": int(level), "estimate": float(value)}
                  for b in design.blocks if b.name in ("session", "position")
                  for level, value in zip(b.columns, beta[slices[b.name]])]
    return {"curves": curves, "effects": effects, "summary": summary, "intercepts": intercepts}


def run(root, out, labels):
    """Fit every outcome under every variant and write one named run."""
    if out.exists():
        raise ValueError(f"Refusing to overwrite run {out}; choose a new --name")
    tx, d = learning_rows(root, labels)
    label_table, classification = load_labels(root, labels)
    s = d[d.free_text].reset_index(drop=True)
    s["Correctness"] = s.correct.astype(float)
    s["Explicit non-answer"] = s.category.eq("explicit_nonanswer").astype(float).where(~s.correct & s.category.ne("blank"))
    out.mkdir(parents=True)
    label_table.to_csv(out / "classifications.csv", index=False)

    def sha(path):
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()

    manifest = {"status": "running", "classification": classification, "model": MODEL,
                "variants": {k: {**MAIN, **v} for k, v in VARIANTS.items()}, "ridge": RIDGE, "ridge_levels": RIDGE_LEVELS,
                "rows_beyond_design": d.attrs["rows_beyond_design"], "prepared_sha256": sha(TX_PATH),
                "score_sha256": {f: sha(root / frame.SCORES / f) for f in tx.attrs["files"]},
                "code_sha256": {p.name: sha(p) for p in [Path(__file__), SHARED]},
                "labels_sha256": sha(Path(classification["path"]) / "labels.parquet")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    tables = {"adjusted_curves": [], "effects": [], "fits": [], "design_effects": []}
    for variant, change in VARIANTS.items():
        for outcome, family in OUTCOMES:
            r = fit(s, outcome, family, {**MAIN, **change}, check=variant == "main")
            tag = {"variant": variant, "outcome": outcome}
            tables["adjusted_curves"] += [{**tag, **row} for row in r["curves"]]
            tables["effects"] += [{**tag, **row} for row in r["effects"]]
            tables["fits"].append({**tag, **r["summary"]})
            if variant == "main":
                tables["design_effects"] += [{"outcome": outcome, **row} for row in r["intercepts"]]
            print(f"  {variant}: {outcome}, {r['summary']['rows']:,} rows", flush=True)
    frames = {name: pd.DataFrame(rows) for name, rows in tables.items()}
    for name, table in frames.items():
        table.to_csv(out / f"{name}.csv", index=False)

    e, fits = frames["effects"], frames["fits"].set_index(["variant", "outcome"])
    order = [o for o, _ in OUTCOMES]

    def grid(rows, index="outcome", reindex=order):
        cells = rows.assign(cell=[f"{c:+.3f} [{lo:+.3f}, {hi:+.3f}]" for c, lo, hi in zip(rows.change, rows.low, rows.high)])
        return cells.pivot(index=index, columns="condition", values="cell").reindex(reindex)[CONDITIONS].to_markdown()

    last = e[e["to"].eq(e.groupby(["variant", "outcome", "condition"])["to"].transform("max"))]
    main12 = e[e.variant.eq("main") & e["to"].eq(12)]
    shape = pd.DataFrame({"log T against a straight line": fits.loc["main", "fit"] - fits.loc["line", "fit"],
                          "an intercept per trial against log T": (fits.loc["categorical", "fit"] - fits.loc["main", "fit"]
                                                                   + 2 * (fits.loc["categorical", "parameters"] - fits.loc["main", "parameters"]))}).reindex(order)
    width = main12.assign(ratio=(main12.high_class - main12.low_class) / (main12.high - main12.low))
    n_free = int(s.shape[0])
    n_errors = int(s.category.eq("substantive_error").sum())
    report = [f"# Part 2: practice curves on the study's design ({classification['set']})", "",
              f"{n_free:,} free-text learning responses from {s[STUDENT].nunique():,} students; {n_errors:,} substantive "
              f"errors, {int(s['Jev closeness z-score'].notna().sum()):,} of them with a Jev closeness z-score. "
              f"{d.attrs['rows_beyond_design']} learning rows past a standard's twelfth trial (students assigned a standard "
              "twice) are left out. Recorded grades are unchanged.", "",
              f"Model: `{MODEL}`. Correctness is on every free-text response (logistic), the explicit non-answer "
              "probability on incorrect non-blank responses (logistic), and each measure's within-question z-score on "
              f"substantive errors (linear; the question's substantive errors during learning set the scale, at least "
              f"{Z_SUPPORT} of them, winsorized at ±{Z_CLIP:g}). Ridge {RIDGE} on the intercepts and curves, {RIDGE_LEVELS} on "
              "the question-group intercepts and the standards' trends. A curve averages the prediction over the "
              "condition's own rows with the opportunity replaced; intervals are delta-method, clustered by student "
              "and question (`low_class`/`high_class`: by class).", "",
              "## Change from the first to the twelfth trial (main model)", "", grid(main12), "",
              "## Shape of the curve", "",
              "AIC differences, negative favouring the first model named (log T and the straight line have the same "
              "number of parameters; the intercept-per-trial model has 44 more):", "",
              shape.round(1).to_markdown(), "",
              "## Every variant, first trial to the last (the 12th; the 3rd repetition under high variability on the "
              "question-group clock)", ""]
    for outcome in order:
        report += [f"**{outcome}**", "", grid(last[last.outcome.eq(outcome)], "variant", list(VARIANTS)), ""]
    report += ["## Class-clustered intervals against the student-and-question ones (main model, 1 to 12)", "",
               width.pivot(index="outcome", columns="condition", values="ratio").reindex(order)[CONDITIONS].round(2).to_markdown(), "",
               "## Fits", "", frames["fits"].to_markdown(index=False), "",
               "`adjusted_curves.csv` has every curve with its observed means and counts, `effects.csv` the contrasts "
               "from the first trial to the 2nd, 3rd and last, `design_effects.csv` the main model's session and "
               "position intercepts (differences between levels are what is identified), `manifest.json` the provenance."]
    (out / "report.md").write_text("\n".join(report))
    manifest["status"] = "complete"
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    (root / "part2" / "README.md").write_text(
        f"# Part 2\n\nCurrent named run: [{out.name}]({out.name}/report.md). "
        "`setup/` holds the session audit and the two clocks "
        "(`setup.py`). Run `scripts/eval/part2/practice_curves.py` with a new name to change the labels or the "
        "model; every run fits the main model and its variants.\n")
    print(f"Completed -> {out}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", nargs="?", type=Path, default=frame.RESULTS)
    p.add_argument("--name", required=True)
    p.add_argument("--labels", type=Path, help=LABELS_HELP)
    a = p.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", a.name):
        p.error("Use a safe run name")
    run(a.root, a.root / "part2" / a.name, a.labels)


if __name__ == "__main__":
    main()
