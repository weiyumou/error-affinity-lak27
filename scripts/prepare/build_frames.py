"""The shared candidate frame every scoring method reads, and where results go.

One row per candidate string: the accepted answers (role ``reference``), the
authored or borrowed distractors (``distractor``) and every distinct non-blank
student string as typed (``response``). A string is stripped, inner whitespace
collapsed, case kept -- "Uterus" and "uterus" are two rows, because a model
scores them differently. Response rows carry how often the string was written,
how often it was graded correct, its bucket and whether it shares a content word
with a distractor the key does not have.

The frame is the only thing the methods share. Jev closeness, Phi-4 PMI and closeness,
Gemini cosine, SBERT cosine and edit similarity all call ``load``
and all write one row per ``(qid, role, text)``, so the methods differ only in the
method and the analyses read them side by side.

Building the frame is an explicit step, run once before anything scores or
classifies; ``load`` refuses to run without one rather than building it on the way.
No method selects its own questions -- selection happens once, here, from the
dataset alone.

The frame also carries the folds used for cross-validation. Every question group is
dealt into one of ``K_FOLDS`` folds, stratified by course, before any response is
classified or scored, so no label and no score can influence which fold a group lands
in; a fitted link is held out one fold at a time, and every analysis otherwise reads all
the data. A results root looks like this, with the input in a directory of its own and
one directory per thing that produced something:

    results/
        input/      candidates.parquet, questions.jsonl, folds.json   <- this file
                    response-labels-regex/      labels.parquet, metadata.json  <- classify_responses.py
                    response-labels-gemini/     one set per judged arm, e.g. flash-3_8-keyed/
                        judges/                 the judge's requests, raw arm caches, agreement/
        scores/     one directory per scorer; the measures every part reads
            jev/        scores.parquet, raw_framed.jsonl, framed_pairs.parquet
            baseline/   baselines.parquet
            phi-4/      pmi.parquet, close.parquet, close_swap.parquet
            gemini-embedding-2/  embed.parquet, the prompt and vector cache, meta.json
        part1/      one directory per label set (labels-<set>/), holding the paper's part-1
                    evidence: validity/ (the categories, the boundaries, the criterion),
                    profiles/ (the question's and the student's share) and key_swap/
        part2/      README.md, setup/ (the audit and the two clocks) and named practice_curves
                    runs (flash-3_8-blind-v3/, ...)
        part3/      README.md, named prediction.py runs (flash-3_8-blind-session8-v2/, ...) and
                    retention.py runs at the post-tests (retention-flash-3_8-blind-v2/), each with
                    report.md, metrics.csv, terms.csv and fits.csv

A score is written once and read by all three parts, so it lives in ``scores``
and not under the part that first needed it. A part directory holds analyses --
what was computed from those scores, and for which section of the paper.

Usage:
    python scripts/prepare/build_frames.py [results]
"""

import argparse
import collections
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

QUESTION_DIR = Path("data/spacing-exp2/prepared/questions")
RESULTS = Path("results")
PART1 = "part1"      # the measure comparison and the evidence built on it
SCORES = "scores"    # one directory per scorer, read by every part
FORMATS = ("Multiple Choice", "Fill in Blank", "Short Answer")
FREE_TEXT = ("Fill in Blank", "Short Answer")
K_FOLDS = 5             # cross-validation folds by question group, stratified by course


def clean(text) -> str:
    """A string's identity: stripped, inner whitespace collapsed, case kept.

    This is the form that keys the frame, goes into every scoring prompt and joins every
    table, so "Uterus" and "uterus" stay two strings: a model scores them differently.
    """
    return re.sub(r"\s+", " ", str(text).strip())


def normalize(text) -> str:
    """The matching form: ``clean`` then case folded. For deciding equality only.

    The platform's grader is case-insensitive, so this is what "the same answer" means
    everywhere it is asked: the dataset's grader-agreement flags, the frame's key and
    distractor buckets, the classifier's accepted-answer rule and the exact-accepted
    category. Never use it on text a model will see. Nothing else is folded: the export
    strips non-ASCII before any of this runs, so there are no curly quotes to straighten.
    """
    return clean(text).casefold()


def load_candidates(question_dir: Path) -> tuple[list[dict], pd.DataFrame]:
    """Every scorable question with its candidate table.

    One candidate row per (question, role, string). Response rows carry the counts behind
    them and a bucket label derived from the grade and the key alone: exact_key,
    paraphrase_ok (graded correct, not a key string), distractor_match, other_wrong, or
    graded_both when the platform graded the same string both ways. The frame carries no
    response-form label: whether a wrong string is an attempt or an abstention is decided
    after the frame is built, by ``prepare/classify_responses.py`` or the external labels
    it is given. ``overlap`` flags a response sharing a word of three or more letters
    with a distractor but not the key.
    """
    questions, rows = [], []
    for path in sorted(question_dir.glob("*.jsonl")):
        with open(path) as fh:
            batch = [json.loads(line) for line in fh]
        for q in batch:
            if q["type"] not in FORMATS:
                continue
            keys = list(dict.fromkeys(clean(a["text"]) for a in q["answers"] if clean(a["text"])))
            distractors = list(dict.fromkeys(clean(d) for d in q["distractors"] if clean(d)))
            key_norm, dis_norm = {normalize(k) for k in keys}, {normalize(d) for d in distractors}
            key_words = {w for k in keys for w in re.findall(r"[a-z]{3,}", normalize(k))}
            dis_words = {w for d in distractors for w in re.findall(r"[a-z]{3,}", normalize(d))} - key_words
            base = {"qid": q["id"], "type": q["type"], "course": q["ds-course"], "qgroup": q["q-group"]}
            questions.append(dict(base, stem=q["question"]["stem"], references=keys, distractors=distractors,
                                  n_responses=len(q["responses"])))
            for k in keys:
                rows.append(dict(base, role="reference", text=k))
            for d in distractors:
                rows.append(dict(base, role="distractor", text=d))
            seen = collections.defaultdict(lambda: [0, 0])
            for r in q["responses"].values():
                s = clean(r["input"])
                if s:
                    seen[s][0] += 1
                    seen[s][1] += int(r["outcome"] == 1)
            for s, (n, n_ok) in seen.items():
                sn = normalize(s)
                if 0 < n_ok < n:
                    bucket = "graded_both"
                elif n_ok == n:
                    bucket = "exact_key" if sn in key_norm else "paraphrase_ok"
                elif sn in dis_norm:
                    bucket = "distractor_match"
                else:
                    bucket = "other_wrong"
                words = set(re.findall(r"[a-z]{3,}", sn))
                rows.append(dict(base, role="response", text=s, n=n, n_correct=n_ok, bucket=bucket,
                                 overlap=bool(words & dis_words)))
    return questions, pd.DataFrame(rows)

def draw_folds(questions: list[dict], k: int = K_FOLDS, seed: int = 0) -> dict:
    """Deal every question group into one of ``k`` folds, stratified by course.

    One row per group, so the fill-in, short-answer and multiple-choice renderings of a
    fact always share a fold. Groups are sorted before the seeded shuffle, so the draw
    depends on the dataset and the seed and on nothing else. Drawn from the question list
    alone, before any classification or score exists.
    """
    table = pd.DataFrame(sorted({(q["qgroup"], q["course"]) for q in questions}), columns=["qgroup", "course"])
    if table.qgroup.duplicated().any():
        raise SystemExit("a question group belongs to more than one course; folds stratify by course")
    fold = np.zeros(len(table), dtype=int)
    for i, (_, held) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(table, table.course), 1):
        fold[held] = i
    return {"k": k, "seed": seed, "stratified_by": "course",
            "folds": dict(zip(table.qgroup, fold.tolist()))}


def load_folds(root: Path = RESULTS) -> dict:
    """The fold assignment, drawn and written beside the frame the first time it is asked for."""
    path = root / "input" / "folds.json"
    if not path.exists():
        qs = [json.loads(line) for line in (root / "input" / "questions.jsonl").read_text().splitlines()]
        path.write_text(json.dumps(draw_folds(qs), indent=1))
        print(f"drew {K_FOLDS} folds by question group -> {path}")
    return json.loads(path.read_text())


def part1_dir(root: Path, labels: str, *name: str) -> Path:
    """Where a part-1 analysis writes, not created: the plain directory for the regex labels,
    a ``labels-<set>`` subdirectory for any other label set (``labels`` is the set's name from
    its metadata), so one label set never overwrites another's tables."""
    return root.joinpath(PART1, *([f"labels-{labels}"] if labels != "regex" else []), *name)


def build(root: Path):
    """Write ``<root>/input/``: questions.jsonl, candidates.parquet and folds.json. No model is called."""
    questions, cands = load_candidates(QUESTION_DIR)
    # An unmounted dataset directory globs to nothing rather than failing, and an
    # empty frame would then be written and scored as if it were the real one.
    if not questions:
        raise SystemExit(f"no scorable questions under {QUESTION_DIR} -- is the dataset linked?")
    dest = out_dir(root, "input")
    with open(dest / "questions.jsonl", "w") as f:
        for q in questions:
            f.write(json.dumps(q) + "\n")
    cands.to_parquet(dest / "candidates.parquet", index=False)
    (dest / "folds.json").write_text(json.dumps(draw_folds(questions), indent=1))
    print(f"{len(questions)} questions, {len(cands)} candidates, {K_FOLDS} folds -> {dest}")
    print(cands.groupby(["type", "role"]).size().unstack(fill_value=0).to_string())
    resp = cands[cands.role == "response"]
    print("\nresponse strings by bucket:")
    print(resp.groupby(["type", "bucket"]).size().unstack(fill_value=0).to_string())
    wrong = resp.overlap & ~resp.bucket.isin(["exact_key", "paraphrase_ok"])
    print(f"\noverlap-flagged wrong responses: {int(wrong.sum())}")
    print(f"per-question candidates: median {cands.groupby('qid').size().median():.0f}, "
          f"max {cands.groupby('qid').size().max()}")
    return questions, cands


def load(root: Path = RESULTS) -> tuple[dict, pd.DataFrame]:
    """The frame: questions by id, and one row per candidate string. Refuses to run without one."""
    inp = root / "input"
    if not ((inp / "candidates.parquet").exists() and (inp / "questions.jsonl").exists()):
        raise SystemExit(f"no frame in {inp}; run scripts/prepare/build_frames.py first")
    with open(inp / "questions.jsonl") as fh:
        qs = {q["qid"]: q for q in map(json.loads, fh)}
    return qs, pd.read_parquet(inp / "candidates.parquet")


def out_dir(root: Path, *name: str) -> Path:
    """``<root>/<name...>/``, created: where one producer's results go.

A measure passes ``SCORES`` and then its own name, so the directory names
    what produced the files and the files name only the measure:
    ``scores/phi-4/pmi.parquet`` rather than ``pmi_phi4.parquet`` loose in the
    root. For a model that directory name is also the column suffix the parts
    read -- ``observations.load_scores`` strips it to letters and digits,
    so ``phi-4`` gives ``pmi_phi4``.
    """
    d = root.joinpath(*name)
    d.mkdir(parents=True, exist_ok=True)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=RESULTS,
                   help="results root; the frame goes in <root>/input/")
    a = p.parse_args()
    build(a.root)


if __name__ == "__main__":
    main()
