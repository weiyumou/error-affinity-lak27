"""Part 2 setup: the audit that ties the export to the source study's design, and the two
clocks that the practice model has to separate from practice.

The study ran twelve practice sessions over six weeks, one per assignment day (W1D1 to W6D2),
24 items each in random order. Each standard got twelve trials: all in one session (massed)
or one per session (spaced), on one question group (low variability) or four (high). This
checks, in order:

1. the prepared export against the original, row by row;
2. the recorded sessions against the study's sessions, and the student's own session count
   against the study's, which part once a student misses a day;
3. each condition against its plan: trials, sessions and question groups per student and
   standard, how far apart consecutive trials and same-question attempts are, whether the
   practised question is the pre-test's, and how widely a massed standard's session varies;
4. drift over the course: first-trial correctness, and the Jev closeness of first-trial errors,
   on the massed standards, which the schedule placed one to a session, by the study's session;
5. fatigue within a session: where the T-th massed trial sits in its session, and how the
   spaced items, which sit at random positions, score by position.

Run: python scripts/eval/part2/setup.py [results] [--labels DIR]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[2] / "prepare"))   # scripts/prepare/: the frame and the labels
sys.path.insert(0, str(Path(__file__).parents[1] / "shared"))   # scripts/eval/shared/: the loader and the measures
import build_frames as frame
from classify_responses import LABELS_HELP
from observations import CONDITIONS, MEASURES, TX_PATH
from practice_curves import QGROUP, STANDARD, STUDENT, learning_rows

ORIGINAL = Path("data/spacing-exp2/original/transactions.txt")
QUARTERS = {1: "1-6", 2: "7-12", 3: "13-18", 4: "19-24"}   # quarters of a session's 24 items


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", nargs="?", type=Path, default=frame.RESULTS)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--labels", type=Path, help=LABELS_HELP)
    args = parser.parse_args()
    out = args.out or args.root / "part2" / "setup"
    out.mkdir(parents=True, exist_ok=True)

    cols = ["Session Id", "Input", "CF (Question Group)", "CF (Topic Text)", "Time"]
    prepared = pd.read_csv(TX_PATH, sep="\t", dtype=str, keep_default_na=False, usecols=[*cols, "CF (Transaction ID)"])
    raw = pd.read_csv(ORIGINAL, sep="\t", dtype=str, keep_default_na=False, usecols=cols)
    checks = {c: prepared[c].equals(raw[c]) for c in cols if c != "Time"}
    checks["parsed time"] = pd.to_datetime(prepared.Time).eq(pd.to_datetime(pd.to_numeric(raw.Time), unit="ms")).all().item()
    if not all(checks.values()) or prepared["CF (Transaction ID)"].duplicated().any():
        raise ValueError(f"Prepared and original rows disagree: {checks}")
    tx, d = learning_rows(args.root, args.labels)

    # 2. The recorded sessions against the study's.
    sessions = d.groupby([STUDENT, "Session Id"]).agg(items=("time", "size"), start=("time", "min"), end=("time", "max"),
                                                       study_session=("study_session", "first"), session=("session", "first"))
    hours = (sessions.end - sessions.start).dt.total_seconds() / 3600
    between = sessions.sort_values("start").groupby(level=0).start.diff().dt.total_seconds().dropna() / 86400
    spaced = d[d.spacing.eq("spaced")]
    facts = {"learning rows": len(d), "rows past a standard's twelfth trial, left out": d.attrs["rows_beyond_design"],
             "students": d[STUDENT].nunique(),
             "students in the source study's analytic sample": d.loc[d.analytic, STUDENT].nunique(),
             "recorded sessions": len(sessions),
             "student days with two session ids": int(sessions.reset_index().groupby([STUDENT, "study_session"]).size().gt(1).sum()),
             "sessions with exactly 24 items": int(sessions["items"].eq(24).sum()),
             "sessions with 12 or fewer items": int(sessions["items"].le(12).sum()),
             "sessions spanning over 24 hours": int(hours.gt(24).sum()),
             "sessions per student, median": float(sessions.groupby(level=0).size().median()),
             "days between a student's consecutive sessions, median": round(float(between.median()), 1),
             "days between a student's consecutive sessions, 10th and 90th percentile":
                 f"{between.quantile(.1):.1f} and {between.quantile(.9):.1f}",
             "student sessions whose own count equals the study's session": round(float(sessions.session.eq(sessions.study_session).mean()), 3),
             "spaced rows whose trial equals the student's own session count": round(float(spaced.trial.eq(spaced.session).mean()), 3),
             "spaced rows whose trial equals the study's session": round(float(spaced.trial.eq(spaced.study_session).mean()), 3)}

    # 3. Each condition against its plan.
    pre = tx[tx["CF (Stage)"].eq("pre-test")].drop_duplicates([STUDENT, STANDARD]).set_index([STUDENT, STANDARD])[QGROUP]
    units = d.groupby([STUDENT, STANDARD, "condition"]).agg(
        trials=("time", "size"), sessions=("Session Id", "nunique"), qgroups=(QGROUP, "nunique"),
        practised=(QGROUP, lambda q: set(q))).reset_index()
    units["pre_test_practised"] = [pre.get((st, k)) in q if (st, k) in pre.index else np.nan
                                   for st, k, q in zip(units[STUDENT], units[STANDARD], units.practised)]
    step = d.groupby([STUDENT, STANDARD]).time.diff().dt.total_seconds() / 60
    rows = []
    for condition in CONDITIONS:
        u, r = units[units.condition.eq(condition)], d.condition.eq(condition)
        repeat = d[r & d.previous_same_item_gap_seconds.notna()]
        rows.append({"condition": condition, "student-standard units": len(u), "trials per unit, median": u.trials.median(),
                     "units with all 12 trials": int(u.trials.eq(12).sum()), "sessions per unit, median": u.sessions.median(),
                     "question groups per unit, median": u.qgroups.median(),
                     "units whose practice includes the pre-test question": round(float(u.pre_test_practised.dropna().astype(bool).mean()), 3),
                     "same-question repeats in the same session": int(repeat.same_session_item_repeat.sum()),
                     "same-question repeats in a later session": int((~repeat.same_session_item_repeat).sum()),
                     "minutes between consecutive trials on the standard, median": round(float(step[r].median()), 1),
                     "minutes between attempts at the same question, median": round(float(repeat.previous_same_item_gap_seconds.median() / 60), 1)})
    conditions = pd.DataFrame(rows)
    massed_units = d[d.spacing.eq("massed")].drop_duplicates([STUDENT, STANDARD])
    placement = massed_units.groupby(STANDARD).agg(students=(STUDENT, "size"), sessions=("study_session", "nunique"))
    placement = placement[placement.students.ge(10)]
    facts["massed standards with 10 or more students"] = len(placement)
    facts["study sessions a massed standard fell into across students, median and minimum"] = \
        f"{placement.sessions.median():.0f} and {placement.sessions.min()}"

    # 4. Drift over the course: the massed standards at their first trial, by the study's session.
    first = d[d.free_text & d.spacing.eq("massed") & d.trial.eq(1)]
    first_errors = first[first.category.eq("substantive_error")]
    drift = pd.DataFrame({"responses": first.groupby("study_session").size(),
                          "correctness": first.groupby("study_session").correct.mean(),
                          "substantive errors": first_errors.groupby("study_session").size(),
                          "Jev closeness of the errors (log-odds)": first_errors.groupby("study_session")["Jev closeness"].mean()})
    early, late = first.study_session.le(2), first.study_session.ge(9)
    facts["massed first-trial correctness, sessions 1-2 and 9-12"] = \
        f"{first[early].correct.mean():.3f} and {first[late].correct.mean():.3f}"
    facts["Jev closeness of massed first-trial errors (log-odds), sessions 1-2 and 9-12"] = \
        f"{first_errors[first_errors.study_session.le(2)]['Jev closeness'].mean():.2f} and " \
        f"{first_errors[first_errors.study_session.ge(9)]['Jev closeness'].mean():.2f}"

    # 5. Fatigue within a session: the massed trials' positions, and the spaced items by position.
    positions = d[d.spacing.eq("massed")].groupby("trial").position.agg(["mean", "size"]).rename(
        columns={"mean": "mean position", "size": "rows"})
    items = d[d.free_text & d.spacing.eq("spaced")].copy()
    items["quarter"] = ((items.position - 1) // 6 + 1).clip(upper=4).map(QUARTERS)
    items["correct_net"] = items.correct - items.groupby([STUDENT, "Session Id"]).correct.transform("mean")
    fatigue = items.groupby("quarter").agg(responses=("correct", "size"), correctness=("correct", "mean"),
                                           correctness_net_of_session=("correct_net", "mean"),
                                           substantive_errors=("category", lambda c: int(c.eq("substantive_error").sum())),
                                           **{f"{m} z-score": (f"{m} z-score", "mean") for m in MEASURES}).reindex(list(QUARTERS.values()))

    audit = pd.DataFrame({"fact": list(facts), "value": [str(v) for v in facts.values()]})
    audit.to_csv(out / "session_audit.csv", index=False)
    conditions.to_csv(out / "design_conditions.csv", index=False)
    drift.to_csv(out / "drift.csv")
    positions.to_csv(out / "massed_positions.csv")
    fatigue.to_csv(out / "fatigue.csv")
    report = ["# Part 2 setup: the session audit and the two clocks", "",
              f"Prepared and original rows agree on sessions, input, groups, standards and parsed timestamps: {checks}.", "",
              "The study ran twelve practice sessions over six weeks, one per assignment day (W1D1 to W6D2), twenty-four "
              "items each in random order. The recorded session is that session: one session id per student and "
              "assignment day, apart from the handful below. A student who misses a day falls behind the study's "
              "count, so the student's own session count and the study's session part. CF (Topic Text) is the "
              "standard; CF (Question Group) is one fact in its four formats.", "",
              audit.to_markdown(index=False), "",
              "Each condition against its plan: twelve trials on a standard, all in one session when massed and one per "
              "session when spaced; on one question group under low variability and four under high. Same-question "
              "repeats inside a session are the massed design, minutes apart after the answer was shown; repeats across "
              "sessions are the spaced design. Neither is a retry.", "",
              conditions.set_index("condition").T.to_markdown(), "",
              "## Drift over the course", "",
              "The massed standards at their first trial, by the study's session (free-text responses). The schedule "
              "placed one massed standard in every session, so a first trial in a late session is a standard not yet "
              "practised late in the course.", "",
              drift.round(3).to_markdown(), "",
              "## Fatigue within a session", "",
              "Mean position of the massed trial T among the session's items (every format):", "",
              positions.round(1).T.to_markdown(), "",
              "The spaced items, which sit at random positions and whose trial does not change within a session, by "
              "quarter of the session (free-text responses; correctness net of the student's session mean; each "
              "measure's mean z-score among the substantive errors):", "",
              fatigue.round(3).to_markdown(), ""]
    (out / "report.md").write_text("\n".join(report))
    print(f"Wrote the session audit ({len(d):,} learning rows) -> {out}")


if __name__ == "__main__":
    main()
