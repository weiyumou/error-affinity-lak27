"""Synthetic checks for the categories, the common-coverage restriction and the clustering."""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

EVAL = Path(__file__).parents[1] / "scripts/eval"
sys.path.insert(0, str(EVAL / "shared"))          # the shared observation loader
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/prepare"))   # the frame and the labels


def load(name, part="part1"):
    spec = importlib.util.spec_from_file_location(name, EVAL / part / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


import classify_responses as rc  # noqa: E402

pv = load("validity")


def classify(data, cands):
    """The prepare step in miniature: label the non-blank free-text strings, then attach them."""
    keys = data.loc[data.free_text & data.text.ne(""), ["CF (Question ID)", "text"]].rename(columns={"CF (Question ID)": "qid"})
    labels = rc.regex_labels(keys, cands)
    return rc.attach(data, labels, cands), labels


def transactions(rows) -> pd.DataFrame:
    """A transaction table with the columns the classifier and the contrasts read."""
    return pd.DataFrame([{"CF (Question ID)": qid, "text": text, "Outcome": outcome,
                          "free_text": True, **rest} for qid, text, outcome, *rest_values in rows
                         for rest in [dict(zip(("qgroup", "value"), rest_values))]])


def test_multiple_choice_rows_carry_no_label_and_no_category():
    data = transactions([("q1", "mitochondria", "1"), ("q1", "ribosome", "0"), ("q1", "", "0")])
    data["free_text"] = False
    data["CF (Question Type)"] = "Multiple Choice"
    cands = pd.DataFrame([{"qid": "q1", "role": "reference", "text": "mitochondria"}])
    joined, labels = classify(data, cands)
    assert labels.empty and joined.category.isna().all() and joined.classification.isna().all()


def test_categories_split_correct_responses_and_keep_hedged_attempts():
    data = transactions([
        ("q1", "mitochondria", "1"), ("q1", "the mitochondria", "1"),
        ("q1", "not sure, but mitochondria", "0"), ("q1", "idk", "0"),
        ("q1", "I don't know", "0"), ("q1", "...", "0"), ("q1", "none", "0"),
        ("q1", "ribosome", "0"), ("q1", "", "0"), ("q1", "Mitochondria ", "1")])
    cands = pd.DataFrame([{"qid": "q1", "role": "reference", "text": "mitochondria"},
                          {"qid": "q1", "role": "distractor", "text": "ribosome"}])
    joined, labels = classify(data, cands)
    got = dict(zip(joined.text, joined.category))
    assert got["mitochondria"] == "accepted_exact"
    # Case and surrounding space are normalized away before the accepted-answer match.
    assert got["Mitochondria "] == "accepted_exact"
    assert got["the mitochondria"] == "accepted_paraphrase"
    # A hedge in front of a proposed answer is still an attempt.
    assert got["not sure, but mitochondria"] == "substantive_error"
    assert got["idk"] == got["I don't know"] == "explicit_nonanswer"
    assert got["..."] == "uninterpretable"
    assert got["none"] == "uninterpretable"          # a placeholder, not an attempt
    assert got["ribosome"] == "substantive_error"
    assert got[""] == "blank"
    assert labels.classification.isin(rc.CLASSES).all() and not labels.text.eq("").any()
    assert set(joined.category) <= set(rc.CATEGORIES)


def test_grading_decides_the_category_not_the_text():
    """The same string graded both ways lands in both categories: the grade is the input."""
    data = transactions([("q1", "cell wall", "1"), ("q1", "cell wall", "0")])
    cands = pd.DataFrame([{"qid": "q1", "role": "reference", "text": "membrane"}])
    joined, _ = classify(data, cands)
    assert list(joined.category) == ["accepted_paraphrase", "substantive_error"]


@pytest.fixture
def contrast_frame():
    """Two question groups of one question each; `good` orders the classes, `flat` does not."""
    rows = []
    for q in ("q1", "q2"):
        for i, category in enumerate(["substantive_error"] * 3 + ["accepted_paraphrase"] * 3):
            rows.append({"qid": q, "qgroup": f"g_{q}", "category": category, "type": "Fill in Blank", "text": "abc",
                         "good": float(i), "flat": 0.5, "gappy": np.nan if (q, i) == ("q2", 0) else float(i)})
    return pd.DataFrame(rows)


COLUMNS = {"good": "good", "flat": "flat", "gappy": "gappy"}


def auc(d, pos, neg, n_boot, **kwargs):
    return pv.auc_table(d, COLUMNS, pos, neg, n_boot=n_boot, seed=0, baseline="flat", **kwargs).set_index("measure")


def test_contrast_reports_coverage_and_scores_every_measure_on_the_same_rows(contrast_frame):
    pos = (contrast_frame.category == "accepted_paraphrase").to_numpy()
    neg = (contrast_frame.category == "substantive_error").to_numpy()
    tab = auc(contrast_frame, pos, neg, 20)
    assert tab.loc["good", "coverage"] == 1.0
    assert tab.loc["gappy", "coverage"] == pytest.approx(11 / 12, abs=5e-5)
    # One missing score removes that row from every measure, so all three see 11 rows.
    assert (tab.n_pos + tab.n_neg == 11).all()
    assert tab.loc["good", "within"] == 1.0 and tab.loc["flat", "within"] == 0.5
    assert tab.loc["good", "within_vs_flat"] == 0.5
    assert tab.loc["flat", "within_vs_flat"] == 0.0


def test_intervals_resample_question_groups_rather_than_rows(contrast_frame):
    """Both questions agree, so every resample of the two groups gives the same AUC."""
    pos = (contrast_frame.category == "accepted_paraphrase").to_numpy()
    neg = (contrast_frame.category == "substantive_error").to_numpy()
    tab = auc(contrast_frame, pos, neg, 50)
    assert tab.loc["good", ["within_low", "within_high"]].tolist() == [1.0, 1.0]
    assert tab.loc["good", "qgroups"] == 2
    # A group drawn twice must not count as two questions' worth of evidence: flipping one
    # group's ordering has to widen the interval rather than leave it at a point.
    flipped = contrast_frame.copy()
    q2 = flipped.qgroup == "g_q2"
    flipped.loc[q2, "good"] = -flipped.loc[q2, "good"]
    wide = auc(flipped, pos, neg, 50)
    assert wide.loc["good", "within"] == 0.5
    assert wide.loc["good", "within_low"] == 0.0 and wide.loc["good", "within_high"] == 1.0


def test_each_measure_on_its_own_rows_loses_the_question_it_misses_a_row_of(contrast_frame):
    pos = (contrast_frame.category == "accepted_paraphrase").to_numpy()
    neg = (contrast_frame.category == "substantive_error").to_numpy()
    tab = auc(contrast_frame, pos, neg, 20, common=False)
    assert tab.loc["gappy", "coverage"] == pytest.approx(11 / 12, abs=5e-5)
    assert tab.loc["good", "questions"] == 2 and tab.loc["gappy", "questions"] == 1
    assert tab.qgroups.eq(2).all()
    assert tab.loc["good", "within"] == 1.0 and tab.loc["flat", "within"] == 0.5
    # Groups, not rows: two agreeing groups leave nothing for a resample to vary.
    assert tab.loc["good", ["within_low", "within_high"]].tolist() == [1.0, 1.0]


def test_examples_skip_questions_too_small_to_rank_in(monkeypatch):
    monkeypatch.setattr(pv, "MEASURES", {"good": "good"})
    rows = []
    for q, n in (("small", 3), ("big", 10)):
        for i in range(n):
            rows.append({"qid": q, "qgroup": q, "type": "Short Answer", "free_text": True,
                         "text": f"{q} response {i}", "good": float(i),
                         "category": "accepted_paraphrase" if i else "substantive_error"})
    ev = pd.DataFrame(rows)
    questions = {q: {"stem": "stem", "references": ["a", "b"]} for q in ("small", "big")}
    ex = pv.examples(ev, questions, per_reason=4, min_pool=8)
    assert set(ex.qid if "qid" in ex else ex.text.str.split().str[0]) == {"big"}
    # The accepted answers are printed inside a markdown table cell.
    assert not ex.accepted.str.contains("|", regex=False).any()
