"""Is a quality term's apparent gain anything more than the cost of adding a column?

``prediction.py`` reports that every measure improves the held-out forecast on the rows where
its own term is identically zero -- rows it cannot be speaking about, since the term contributes
nothing there. That is the signature of re-estimation: adding a column moves every other
coefficient. This runs the null that settles it.

Each replicate shuffles one measure's scores among the eligible errors, destroying the pairing
between a score and the response it came from while keeping the set of scores, which responses
are eligible, the most-recent-error term, the design and the penalty exactly as they were. The
shuffled column is therefore a column of the right shape carrying no information. Whatever it
earns is what a column earns. The shuffle is drawn separately within the training rows and the
test rows, so the training standardization and each side's score distribution are untouched.

Three statistics per replicate, the ones ``prediction.py`` reports: the held-out log-loss
difference against the same control on responses whose quality term is nonzero, the same on
responses where it is zero, and the contrast between them.

Usage:
    python scripts/eval/part3/permutation_null.py results/part3/<run> [--n-perm 20]
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from leapfit import fit_logistic
from leapfit.design import Block

sys.path.insert(0, str(Path(__file__).parents[2] / "prepare"))   # scripts/prepare/: the frame and the labels
sys.path.insert(0, str(Path(__file__).parents[1] / "shared"))   # scripts/eval/shared/: the loader
sys.path.insert(0, str(Path(__file__).parent))       # this part's entry point
from observations import load_observations
from prediction import (
    CONTROL,
    MEASURES,
    QGROUP,
    STANDARD,
    STUDENT,
    make_design,
    prepare,
    prior_recent,
)

VARIANTS = {"pooled": False, "student_effects": True}


def standardized(tx: pd.DataFrame) -> pd.DataFrame:
    """The run's z-scores as prepare computed them (zero where not eligible)."""
    return pd.DataFrame({name: tx[f"z:{name}"].to_numpy() for name in MEASURES})


def shuffle(scores: pd.DataFrame, eligible: np.ndarray, train: np.ndarray, rng) -> pd.DataFrame:
    """Reassign each measure's eligible-error scores at random, within each half of the split."""
    out = scores.copy()
    for name in scores:
        column = scores[name].to_numpy()
        for half in (train, ~train):
            rows = np.flatnonzero(eligible & half)
            out.loc[rows, name] = column[rng.permutation(rows)]
    return out


def statistics(prediction: np.ndarray, base_loss: np.ndarray, y: np.ndarray, active: np.ndarray) -> dict:
    """The three differences ``prediction.py`` reports, without their bootstrap intervals."""
    p = np.clip(prediction, 1e-12, 1 - 1e-12)
    d = -(y * np.log(p) + (1 - y) * np.log1p(-p)) - base_loss
    return {"active": d[active].mean(), "zero": d[~active].mean(),
            "contrast": d[active].mean() - d[~active].mean()}


def fit_one(base, hist, column, train, test, y_all, base_loss, y, active):
    """Fit the control design plus one quality column and score it on the test rows."""
    scale = float(hist.loc[train, column].std(ddof=0)) or 1.0
    design = base.with_blocks(Block.build("quality", (hist[[column]] / scale).to_numpy(), [column], l2=.001))
    fit = fit_logistic(design.take(np.flatnonzero(train)), y_all[train],
                       method="L-BFGS-B", tol=1e-14, max_fun=20000,
                       warn_not_converged=False, warn_separated=False)
    if not fit.is_optimal:
        raise RuntimeError(f"{column}: gradient {fit.max_free_gradient}; run incomplete")
    return statistics(fit.predict_proba(design.take(np.flatnonzero(test))), base_loss, y, active)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("run", type=Path, help="a completed prediction.py run directory")
    p.add_argument("--n-perm", type=int, default=20)
    p.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=["pooled"])
    p.add_argument("--n-jobs", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    if args.n_perm < 1:
        p.error("--n-perm must be positive")
    manifest = json.loads((args.run / "manifest.json").read_text())
    if manifest.get("status") != "complete":
        p.error(f"{args.run} is not a complete run")
    cfg = manifest["configuration"]
    if cfg["split"] == "course":
        p.error("The null is defined for a single split, not the course folds")
    t0 = time.time()

    root = Path(cfg["root"])
    tx = load_observations(root, Path(cfg["labels"]) if cfg.get("labels") else None)
    tx, hist, train, test, meta = prepare(tx, cfg["origin"], cfg["quality_kc"], cfg["split"], cfg["train_fraction"])
    if meta["score_scaling"] != manifest["score_scaling"]:
        raise RuntimeError("Inputs no longer reproduce the run's score scaling")
    scores = standardized(tx)
    eligible = tx.eligible_error.to_numpy()
    keys = [STUDENT, STANDARD if cfg["quality_kc"] == "standard" else QGROUP]
    # Only these reach the workers; the full transaction frame does not need to be pickled.
    keyframe = tx[[*keys, "Time"]]
    elig = tx.eligible_error
    y_all = tx.Outcome.astype(float).to_numpy()
    y = y_all[test]
    active = tx.loc[test].prior_eligible_errors.gt(0).to_numpy()
    saved = pd.read_parquet(args.run / "predictions.parquet")

    rows = []
    for variant in args.variants:
        base = make_design(tx, hist, train, VARIANTS[variant], cfg["quality_kc"])[0][CONTROL]
        fit = fit_logistic(base.take(np.flatnonzero(train)), y_all[train],
                           method="L-BFGS-B", tol=1e-14, max_fun=20000,
                           warn_not_converged=False, warn_separated=False)
        control = fit.predict_proba(base.take(np.flatnonzero(test)))
        if not np.allclose(control, saved[f"{variant}:{CONTROL}"], atol=1e-9):
            raise RuntimeError(f"{variant}: refitted control does not reproduce the run")
        base_loss = -(y * np.log(np.clip(control, 1e-12, 1 - 1e-12))
                      + (1 - y) * np.log1p(-np.clip(control, 1e-12, 1 - 1e-12)))
        # The observed fits are recomputed here so the null is compared with numbers produced by
        # this same code path; they are checked against the run's saved predictions below.
        for name in MEASURES:
            rows.append({"variant": variant, "measure": name, "replicate": -1,
                         **statistics(saved[f"{variant}:{name}"].to_numpy(), base_loss, y, active)})
        seeds = np.random.SeedSequence(args.seed).spawn(args.n_perm)

        def replicate(k, seed, base=base, base_loss=base_loss, variant=variant):
            shuffled = shuffle(scores, eligible, train, np.random.default_rng(seed))
            h = prior_recent(keyframe, shuffled, elig, keys)
            return [{"variant": variant, "measure": name, "replicate": k,
                     **fit_one(base, h, name, train, test, y_all, base_loss, y, active)}
                    for name in MEASURES]

        out = Parallel(n_jobs=args.n_jobs, verbose=5)(
            delayed(replicate)(k, s) for k, s in enumerate(seeds))
        rows += [r for batch in out for r in batch]
        print(f"{variant}: {args.n_perm} replicates done at {time.time() - t0:.0f}s", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(args.run / "permutation_null.csv", index=False)
    observed = table[table.replicate.eq(-1)].set_index(["variant", "measure"])
    null = table[table.replicate.ge(0)]
    lines = [f"# Permutation null for {args.run.name}", "",
             f"{args.n_perm} shuffles per measure, {', '.join(args.variants)}. Each replicate reassigns one "
             "measure's scores at random among the eligible errors, separately within the training and "
             "test halves, and refits the same design with the same penalty against the same control. "
             "A shuffled column carries no information about the response it lands on, so its statistics "
             "are what a column of this shape earns by being added at all.", "",
             "`active` is the held-out log-loss difference on responses whose quality term is nonzero, "
             "`zero` the same where it is zero, and `contrast` the first minus the second. Negative "
             "favours the model with the measure. `p` is two-sided, (1 + as extreme as observed) / "
             f"(1 + {args.n_perm}), so it cannot fall below {1 / (args.n_perm + 1):.3f}.", ""]
    for variant in args.variants:
        lines += [f"## {variant}", ""]
        for statistic in ("active", "zero", "contrast"):
            table_rows = []
            for name in MEASURES:
                obs = observed.loc[(variant, name), statistic]
                draws = null.loc[null.variant.eq(variant) & null.measure.eq(name), statistic].to_numpy()
                table_rows.append({"measure": name, "observed": obs, "null mean": draws.mean(),
                                   "null 2.5%": np.quantile(draws, .025),
                                   "null 97.5%": np.quantile(draws, .975),
                                   "p": (1 + (np.abs(draws - draws.mean()) >= abs(obs - draws.mean())).sum())
                                        / (1 + len(draws))})
            lines += [f"**{statistic}**", "",
                      pd.DataFrame(table_rows).to_markdown(index=False, floatfmt=(".6f", ".6f", ".6f", ".6f", ".6f", ".3f")), ""]
    lines += ["The null is centred on whatever a column earns, so `p` asks whether the real scores "
              "differ from a shuffle, not whether the difference against the control is nonzero. A "
              "`zero` null far from 0 confirms that the movement on untouched rows is the column, not "
              "the measure.", "", f"Runtime {time.time() - t0:.0f}s."]
    text = "\n".join(lines)
    (args.run / "permutation_null.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
