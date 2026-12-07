"""Response-form labels for every free-text string in the frame, decided before scoring.

The frame carries a grade-and-key bucket but no response-form label. This step adds one
for every non-blank free-text string the platform graded wrong at least once: whether it is
a substantive attempt, an explicit non-answer, or uninterpretable. Strings the
platform accepted every time they were typed are correct answers, exact or not, and their
category is decided by the grade alone, so they are never labeled. A label is decided from
the text and the accepted answers alone, never from a grade or a quality score.

Label sets are kept side by side under ``<root>/input/``, one directory per labeler:
``response-labels-regex/`` holds the built-in ``regex-v1`` labels, and any other labeler
holds an external table given with ``--source``. A labeler that produces several sets
keeps each in a named subdirectory, so ``llm_judge/judge_responses.py`` exports each arm
to ``response-labels-gemini/<arm>/``. Every set is a folder carrying ``labels.parquet`` and
``metadata.json``, which names the labeler, the set, the classifier, its patterns or source
file, the command that rebuilds it and the hash of the frame it was built for. Every
analysis script takes ``--labels <folder>`` (default the paper's set,
``<root>/input/response-labels-gemini/flash-3_8-blind``)
and reads exactly one set, through ``eval/shared/observations.load_observations`` or
``attach``, so a label is decided in one place and every part reads the same one.

The built-in classifier matches an abstention regex against the whole response, so "not
sure, but mitochondria" stays an attempt; punctuation-only strings and placeholders such
as ``none`` and ``n/a`` are uninterpretable; a string matching an accepted answer is an
attempt whatever else it looks like. It is a transparent lexical instrument, not a
validated annotation.

``attach`` joins a label set to a transaction table and derives the paper's categories:
the platform's outcome separates correct from incorrect, an accepted-answer match splits
the correct responses into exact and paraphrase, and the form label names the incorrect
ones. Blank responses are ``blank``. A multiple-choice row carries no label and no
category at all: a chosen option has no response form, and no judge sees one. A correct
response whose string was never graded wrong has the classification ``accepted``.

Usage:
    python scripts/prepare/classify_responses.py [results]                       # regex-v1 -> response-labels-regex/
    python scripts/prepare/classify_responses.py [results] --labeler <name> --source labels.parquet [--name <set>]
"""

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import build_frames as frame
from build_frames import normalize

VERSION = "regex-v1"
REGEX = "regex"              # the built-in labeler's name
PAPER_LABELS = ("gemini", "flash-3_8-blind")   # the paper's label set, and every script's default
LABELS_HELP = ("path to a label set folder holding labels.parquet and metadata.json; "
               "default <root>/input/response-labels-gemini/flash-3_8-blind, the paper's")
CLASSES = {"blank", "explicit_nonanswer", "uninterpretable", "substantive_attempt"}
# The paper's response categories: correctness splits the graded-correct responses by
# whether they match an accepted answer, and the form classifier names the rest.
CATEGORIES = ("accepted_exact", "accepted_paraphrase", "substantive_error",
              "explicit_nonanswer", "uninterpretable", "blank")
# Whole-response matches prevent 'I don't know, but X' from becoming an abstention.
ABSTENTION = re.compile(
    r"(?:sorry[, ]+)?(?:idk|i\s*d[o']?n'?t\s*know|dont\s+know|i\s+do\s+not\s+know|"
    r"i\s+(?:have\s+)?no\s+idea|no\s+idea|(?:i(?:'m|\s+am)\s+)?not\s+sure|"
    r"i\s+(?:d[o']?n'?t|do\s+not)\s+(?:remember|understand)|"
    r"i\s+(?:cannot|can'?t)\s+(?:answer|remember)|i\s+give\s+up|skip|no\s+s[eé])"
    r"[.!?,\s]*", re.IGNORECASE)
PLACEHOLDER = re.compile(r"(?:none|nothing|n/?a|unknown)[.!?,\s]*", re.IGNORECASE)
PUNCTUATION = re.compile(r"[.?,!;:_\s]+")


def labels_dir(root: Path, labeler: str, name: str | None = None) -> Path:
    """``<root>/input/response-labels-<labeler>/[<name>/]``, not created."""
    for part in (labeler, name) if name is not None else (labeler,):
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", part):
            raise ValueError(f"A labeler or set name is lowercase letters, digits, - and _: {part!r}")
    return root / "input" / f"response-labels-{labeler}" / (name or "")


def accepted_answers(candidates: pd.DataFrame) -> set:
    refs = candidates[candidates.role.eq("reference")]
    return set(zip(refs.qid, refs.text.map(normalize)))


def regex_labels(keys: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """``regex-v1`` over one row per non-blank (qid, text): classification and the rule that fired."""
    labels = keys[["qid", "text"]].drop_duplicates().reset_index(drop=True)
    normalized = labels.text.map(normalize)
    labels["rule"] = np.select(
        [normalized.str.fullmatch(ABSTENTION), normalized.str.fullmatch(PUNCTUATION),
         normalized.str.fullmatch(PLACEHOLDER)],
        ["whole_abstention", "punctuation_only", "placeholder"], default="residual_attempt")
    labels["classification"] = labels.rule.map({
        "whole_abstention": "explicit_nonanswer", "punctuation_only": "uninterpretable",
        "placeholder": "uninterpretable", "residual_attempt": "substantive_attempt"})
    accepted = accepted_answers(candidates)
    matches = pd.Series([(q, t) in accepted for q, t in zip(labels.qid, normalized)])
    labels.loc[matches, ["classification", "rule"]] = ["substantive_attempt", "accepted_reference_match"]
    return labels


def external_labels(source: Path, keys: pd.DataFrame) -> pd.DataFrame:
    """A complete label table from a file; never a partial import."""
    labels = (pd.read_parquet(source) if source.suffix == ".parquet"
              else pd.read_csv(source, dtype=str, keep_default_na=False))
    if not {"qid", "text", "classification"} <= set(labels.columns):
        raise ValueError("Classification input needs qid, text, classification columns")
    labels = labels[["qid", "text", "classification"]].copy()
    if labels.isna().any().any():
        raise ValueError("Null label identities or classifications")
    labels["text"] = labels.text.map(frame.clean)
    if labels.duplicated(["qid", "text"]).any():
        raise ValueError("Duplicate question/text labels after whitespace normalization")
    if not labels.classification.isin(CLASSES).all():
        raise ValueError(f"Unknown classification; allowed: {sorted(CLASSES)}")
    if not labels.text.eq("").equals(labels.classification.eq("blank")):
        raise ValueError("Blank labels must correspond exactly to empty text")
    labels = labels[labels.text.ne("")].assign(rule="external")
    labels = keys[["qid", "text"]].drop_duplicates().merge(labels, on=["qid", "text"], how="left",
                                                          validate="one_to_one")
    if labels.classification.isna().any():
        raise ValueError(f"Classification input misses {int(labels.classification.isna().sum())} "
                         "free-text question/string keys")
    return labels.reset_index(drop=True)


def build(root: Path = frame.RESULTS, labeler: str = REGEX, source: Path | None = None,
          name: str | None = None, rebuild: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Label every ever-wrong free-text string in the frame and write one label set beside it.

    ``name`` puts the set in a subdirectory of the labeler's, for a labeler that produces
    several; the set is then known as ``<labeler>-<name>``. ``rebuild`` is the command that
    reproduces the set, recorded so a stale set can say how to refresh itself.
    """
    if (labeler == REGEX) == (source is not None):
        raise ValueError(f"the {REGEX} labeler is the built-in classifier and takes no --source; "
                         "any other labeler name needs one")
    if labeler == REGEX and name is not None:
        raise ValueError(f"the {REGEX} labeler produces one set and takes no --name")
    _, cands = frame.load(root)
    keys = cands[cands.role.eq("response") & cands.type.isin(frame.FREE_TEXT) & cands.text.ne("")
                 & cands.n_correct.lt(cands.n)]
    if source is None:
        labels = regex_labels(keys, cands)
        metadata = {"labeler": labeler, "classifier": VERSION, "source": None, "source_sha256": None,
                    "patterns": {"abstention": ABSTENTION.pattern, "placeholder": PLACEHOLDER.pattern,
                                 "punctuation": PUNCTUATION.pattern}}
    else:
        labels = external_labels(source, keys)
        metadata = {"labeler": labeler, "classifier": "external", "source": str(source.resolve()),
                    "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
    metadata["set"] = labeler if name is None else f"{labeler}-{name}"
    metadata["rebuild"] = rebuild or " ".join(
        ["python scripts/prepare/classify_responses.py"]
        + ([] if source is None else ["--labeler", labeler, "--source", str(source.resolve())])
        + ([] if name is None else ["--name", name]))
    metadata["candidates_sha256"] = hashlib.sha256((root / "input/candidates.parquet").read_bytes()).hexdigest()
    metadata["labeled_keys"] = len(labels)
    metadata["classification_counts"] = labels.classification.value_counts().to_dict()
    dest = labels_dir(root, labeler, name)
    dest.mkdir(parents=True, exist_ok=True)
    labels.to_parquet(dest / "labels.parquet", index=False)
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=1))
    print(f"{metadata['set']} ({metadata['classifier']}): {len(labels)} strings labeled -> {dest}")
    print(labels.classification.value_counts().to_string())
    return labels, metadata


def load_labels(root: Path = frame.RESULTS, labels: Path | None = None) -> tuple[pd.DataFrame, dict]:
    """One label set folder and its metadata; refuses a missing set or one built for another frame.

    ``labels`` is the folder; ``None`` is the paper's set under ``root``. The metadata comes back
    with ``path`` added, so a caller can hash the file it read; its ``set`` names the set in a
    manifest or an output directory.
    """
    dest = Path(labels) if labels is not None else labels_dir(root, *PAPER_LABELS)
    if not ((dest / "labels.parquet").exists() and (dest / "metadata.json").exists()):
        raise SystemExit(f"no label set in {dest}: it needs labels.parquet and metadata.json, which "
                         "scripts/prepare/classify_responses.py writes")
    metadata = json.loads((dest / "metadata.json").read_text())
    current = hashlib.sha256((root / "input/candidates.parquet").read_bytes()).hexdigest()
    if metadata["candidates_sha256"] != current:
        raise SystemExit(f"{dest} was built for another frame; rebuild it: {metadata['rebuild']}")
    metadata["path"] = str(dest)
    return pd.read_parquet(dest / "labels.parquet"), metadata


def attach(data: pd.DataFrame, labels: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """The transaction table with ``classification`` and the paper's ``category`` on every row.

    A transaction table joined to scores carries a ``qid`` of its own, missing wherever no
    score matched; it is replaced by the transaction's question so ``qid`` is never missing.
    """
    d = (data.drop(columns="qid", errors="ignore")
         .merge(labels[["qid", "text", "classification"]], left_on=["CF (Question ID)", "text"],
                right_on=["qid", "text"], how="left", validate="many_to_one"))
    d["qid"] = d["CF (Question ID)"]
    if "free_text" not in d.columns:
        d["free_text"] = d["CF (Question Type)"].isin(frame.FREE_TEXT)
    d["correct"] = d.Outcome.eq("1")
    missing = d.free_text & d.text.ne("") & ~d.correct & d.classification.isna()
    if missing.any():
        raise ValueError(f"{int(missing.sum())} incorrect free-text responses carry no label; the frame "
                         "and the labels disagree, so rerun classify_responses.py")
    d["classification"] = np.select([d.text.eq(""), d.classification.isna()],
                                    ["blank", "accepted"], default=d.classification)
    # Grading and form are separate inputs to the category: the platform's outcome decides
    # correct from incorrect, an accepted-answer match splits the correct ones, and the form
    # label names the incorrect ones. No quality score is read anywhere in this.
    accepted = accepted_answers(candidates)
    d["key_match"] = [(q, t) in accepted for q, t in zip(d["CF (Question ID)"], d.text.map(normalize))]
    d["category"] = np.select(
        [d.text.eq(""), d.correct & d.key_match, d.correct],
        ["blank", "accepted_exact", "accepted_paraphrase"],
        default=d.classification.replace({"substantive_attempt": "substantive_error"}))
    # A multiple-choice row is a chosen option, not a response with a form: no label, no category.
    d.loc[~d.free_text, ["classification", "category"]] = np.nan
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS)
    p.add_argument("--labeler", default=REGEX, help=f"name of the label set; {REGEX} is the built-in classifier")
    p.add_argument("--source", type=Path, help="a complete external label table, required for any other labeler")
    p.add_argument("--name", help="a subdirectory under the labeler's, for a labeler with several sets")
    a = p.parse_args()
    build(a.root, a.labeler, a.source, a.name)


if __name__ == "__main__":
    main()
