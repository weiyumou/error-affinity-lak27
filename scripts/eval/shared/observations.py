"""The transaction table every part reads, joined to whichever measures have been scored.

One row per transaction from the prepared export, with the candidate frame's bucket, the
response-form label and category, and every score file that exists beside it. Part 1
categorises these rows and compares the measures on them, part 2 follows them over a
student's practice episodes (``encounters`` builds those), part 3 accumulates them into
forecasts, so the loader is here rather than inside any one part, and so is the list of
the six measures every part reports.

Each method's file is optional: Phi-4 PMI or closeness can be read without Jev having run,
and vice versa. Only the frame is required.
"""

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit

sys.path.insert(0, str(Path(__file__).parents[2] / "prepare"))   # scripts/prepare/: the frame
import build_frames as frame
import classify_responses as classify

TX_PATH = Path("data/spacing-exp2/prepared/tx_prepared.txt")
FREE_TEXT = ("Fill in Blank", "Short Answer")
# The six measures, name -> column of the table below, in the order every part reports
# them. The name is the one the paper, its figures and its tables use, so every result a
# part writes carries it; the parts import this one map, so a renamed column or a seventh
# measure is one edit. Both judges answer the same question, whether the response is close
# to the accepted answer, and both are read as the log-odds of their True reply; their
# correctness readouts are scored but are not measures.
CONDITIONS = ["spaced, low variability", "spaced, high variability",
              "massed, low variability", "massed, high variability"]   # the study's 2 x 2 design
DESIGN_REPETITIONS = {"low": 12, "high": 3}   # repetitions of a question group per standard, by variability
STUDY_SESSIONS = {f"W{w}D{k}": 2 * (w - 1) + k for w in range(1, 7) for k in (1, 2)}   # assignment day -> the study's session, 1 to 12
MEASURES = {"Edit similarity": "edit", "SBERT cosine": "sbert", "Gemini cosine": "embed_geminiembedding2",
            "Phi-4 PMI": "pmi_phi4", "Phi-4 closeness": "close_phi4", "Jev closeness": "framed_close"}
Z_SUPPORT, Z_CLIP = 5, 3.0   # the standardized measure: errors a question needs, and the winsorizing bound
JEV_CLIP = 0.005             # half of Jev's two-decimal rounding step: 0.00 and 1.00 become finite log-odds


def within_question_z(scores, qid, pool) -> pd.DataFrame:
    """The within-question z-score, the one standardized measure Parts 2 and 3 model.

    Each score is centred on its question's mean and divided by its question's spread (ddof
    0), both computed over the rows in ``pool`` (a boolean array: the substantive errors that
    define the question's scale), so every question sits at zero and every measure is in
    units of the question's own spread, while the distances between a question's errors,
    which a rank would discard, are kept. Rows outside the pool are scored against the pool's
    scale, which is how a test-period error is standardized against the training period's
    errors in Part 3. The z-score is undefined (NaN) where the question has fewer than
    ``Z_SUPPORT`` pool rows or no spread among them, and it is winsorized at ±``Z_CLIP``, so
    that an error on a question whose scale rests on a few errors cannot dominate a mean.
    ``scores`` is a DataFrame or Series of raw scores; the result has the same shape.
    """
    values = pd.DataFrame(scores).astype(float)
    pooled = values.where(np.broadcast_to(np.asarray(pool, bool)[:, None], values.shape))
    grouped = pooled.groupby(np.asarray(qid))
    n, mean, sd = grouped.transform("count"), grouped.transform("mean"), grouped.transform("std", ddof=0)
    return ((values - mean) / sd).where(n.ge(Z_SUPPORT) & sd.gt(0)).clip(-Z_CLIP, Z_CLIP)


def load_scores(root: Path, roles: tuple[str, ...] = ("response",)) -> pd.DataFrame:
    """One row per candidate string of the given roles, with every measure that has been scored.

    The frame supplies the rows and the bucket; each score file that exists beside it is one
    more merge. ``attrs["files"]`` lists the files read, relative to the scores directory, so a
    caller can record what it scored against. This is the string-level table
    ``load_observations`` attaches to transactions, and the one the distractor-level checks
    read directly.
    """
    _, cands = frame.load(root)
    scores = cands[cands.role.isin(roles)][["qid", "role", "text", "bucket"]]
    measures = root / frame.SCORES
    files = []
    # These two keep their own column names -- `sbert`, `framed_close` -- because
    # there is one of each, where a model measure exists once per model.
    for f in (measures / "jev" / "scores.parquet", measures / "baseline" / "baselines.parquet"):
        if f.exists():
            m = pd.read_parquet(f)
            m = m[m.role.isin(roles)] if "role" in m.columns else m
            if "framed_close" in m.columns:
                # Jev reports its closeness as a two-decimal probability; the measure is its
                # log-odds, clipped at half the rounding step so 0.00 and 1.00 stay finite,
                # which is the scale Phi-4 closeness is read on below.
                m = m.assign(framed_close=logit(m["framed_close"].clip(JEV_CLIP, 1 - JEV_CLIP)))
            scores = scores.merge(m.drop(columns=[c for c in ("bucket",) if c in m.columns]),
                                  on=["qid", "role", "text"], how="left")
            files.append(f)
    # Every other method writes the same (qid, role, text) contract, one file
    # per measure inside a directory named for the model, so each is one more
    # merge and nothing downstream has to know which method it is. A second
    # model is a second directory, not a second code path: its name becomes the
    # column suffix, so `scores/phi-4/pmi.parquet` gives `pmi_phi4`.
    found = []
    for name, cols in [("pmi", ["pmi", "pmi_frame", "pmi_base"]), ("close", ["close"]),
                       ("embed", ["embed", "embed_raw", "embed_margin"])]:
        for f in sorted(measures.glob(f"*/{name}.parquet")):
            m = pd.read_parquet(f)
            if cols[0] not in m.columns:
                continue  # anything else that happens to share the name
            # The first column identifies the measure; the rest are variants it
            # may or may not carry, so a file written before one was added still
            # merges and simply brings fewer columns.
            have = [c for c in cols if c in m.columns]
            # A closeness judgement (`close`) is kept as the scorer wrote it: the log-odds of
            # True against False, combined over several accepted answers on that scale. Both
            # judges are therefore on the log-odds scale; a part that wants to read one as a
            # probability applies the sigmoid itself.
            # One directory per model, so the suffix comes off the directory:
            # scores/phi-4/pmi.parquet gives pmi_phi4. Same rule as frame.out_dir,
            # which is what made it.
            tag = "_" + re.sub(r"[^0-9a-z]", "", f.parent.name.lower())
            scores = scores.merge(m[["qid", "role", "text", *have]]
                                  .rename(columns={c: c + tag for c in have}),
                                  on=["qid", "role", "text"], how="left")
            found += [c + tag for c in have]
            files.append(f)
    keep = ["qid", "role", "text", "bucket", *[c for c in
            ("framed_close", "framed_correct", "sbert", "edit", *found)
            if c in scores.columns]]
    out = scores[keep].reset_index(drop=True)
    out.attrs["files"] = [str(f.relative_to(measures)) for f in files]
    return out


def load_observations(root: Path, labels: Path | None = None) -> pd.DataFrame:
    """Transactions joined to whichever measures have been scored and to one label set; one row per observation."""
    cols = ["Anon Student Id", "Session Id", "Problem Name", "Step Name", "Time", "Outcome", "Input",
            "CF (Question Type)", "CF (Topic Text)", "CF (Question ID)", "CF (Question Group)", "CF (Stage)",
            "Condition Name", "Condition Name.1", "Level (Course)", "Class", "CF (Timed Out)", "CF (Assignment Day)"]
    tx = pd.read_csv(TX_PATH, sep="\t", dtype=str, keep_default_na=False, usecols=cols)
    tx["text"] = tx["Input"].map(frame.clean)
    scores = load_scores(root)
    files = scores.attrs["files"]
    scores = scores.drop(columns="role")
    cands = frame.load(root)[1]
    tx = tx.merge(scores, left_on=["CF (Question ID)", "text"], right_on=["qid", "text"], how="left")
    # The response-form labels are decided once, in prepare/classify_responses.py; this is
    # where every part picks them up, along with the paper's categories.
    tx = classify.attach(tx, classify.load_labels(root, labels)[0], cands)
    _scored = tx["framed_close"] if "framed_close" in tx.columns else tx["bucket"]
    tx["scored_failure"] = (tx["CF (Question Type)"].isin(FREE_TEXT) & tx.Outcome.eq("0")
                            & tx.text.ne("") & _scored.notna())
    tx = tx.sort_values(["Anon Student Id", "Time"], kind="stable").reset_index(drop=True)
    tx["First Attempt"] = np.where(tx.Outcome.eq("1"), "correct", "incorrect")
    tx["KC (standard)"] = tx["CF (Topic Text)"]
    tx["Opportunity (standard)"] = tx.groupby(["Anon Student Id", "KC (standard)"]).cumcount() + 1
    tx["First Transaction Time"] = tx["Time"]
    tx.attrs["files"] = files   # the score files behind the columns, relative to the scores directory
    return tx


def encounters(tx: pd.DataFrame) -> pd.DataFrame:
    """The learning-stage rows on the source study's clock.

    The recorded session is the study's practice session, one per assignment day. Each row
    gets the student's own session order (``session``), the study's session it belongs to
    (``study_session``, 1 to 12 from the assignment day; the two differ once a student misses
    a day), its ``position`` among the session's items, its spacing and variability and their
    ``condition``, its ``repetition`` of the question group (the same fact in any format: 1 to
    12 under low variability, 1 to 3 under high) and its ``trial`` on the standard (1 to
    12), all counted over every learning format in time order, and whether it repeats an
    item met earlier in the same session, with the elapsed seconds. Massed standards
    repeat within one session and spaced ones across sessions; that is the design, not a
    retry. Rows keep every column they came with; ``text`` and ``free_text`` are added
    when the table lacks them.
    """
    student = "Anon Student Id"
    d = tx[tx["CF (Stage)"].eq("learning")].copy()
    d["time"] = pd.to_datetime(d.Time)
    d["source_row"] = d.index
    d = d.sort_values([student, "time", "source_row"], kind="stable")
    d["session"] = d.groupby(student)["Session Id"].transform(lambda s: pd.factorize(s)[0] + 1)
    d["study_session"] = d["CF (Assignment Day)"].map(STUDY_SESSIONS)
    d["position"] = d.groupby([student, "Session Id"]).cumcount() + 1
    d["spacing"] = d["Condition Name"].map({"wide": "spaced", "narrow": "massed"})
    d["variability"] = d["Condition Name.1"]
    if d.spacing.isna().any() or ~d.variability.isin(["low", "high"]).all():
        raise ValueError("Unexpected condition names; expected wide/narrow and low/high")
    d["condition"] = d.spacing + ", " + d.variability + " variability"
    d["repetition"] = d.groupby([student, "CF (Question Group)"]).cumcount() + 1
    d["trial"] = d.groupby([student, "CF (Topic Text)"]).cumcount() + 1
    prev_item = d.groupby([student, "CF (Question ID)"]).shift()
    d["previous_same_item_gap_seconds"] = (d.time - prev_item.time).dt.total_seconds()
    d["same_session_item_repeat"] = d["Session Id"].eq(prev_item["Session Id"])
    if "text" not in d.columns:
        d["text"] = d.Input.map(frame.clean)
    if "free_text" not in d.columns:
        d["free_text"] = d["CF (Question Type)"].isin(frame.FREE_TEXT)
    return d
