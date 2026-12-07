"""Classifier replacement, penalised fitting, and clustered uncertainty checks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp
from scipy.special import expit

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/prepare"))
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/eval/part2"))
from classify_responses import attach, external_labels, regex_labels
from practice_curves import clustered_covariance, fit_mean


def keys(d):
    return d.loc[d.text.ne(""), ["CF (Question ID)", "text"]].rename(columns={"CF (Question ID)": "qid"})


def test_regex_distinguishes_abstention_from_uncertain_answers():
    text = ["", "IDK!", "I'm not sure.", "I don't know, but mitochondria", "???", "none", "no se", "a wrong answer"]
    d = pd.DataFrame({"CF (Question ID)": "q", "text": text, "free_text": True, "Outcome": "0"})
    refs = pd.DataFrame({"qid": ["q"], "role": ["reference"], "text": ["none"]})
    labels = regex_labels(keys(d), refs)
    assert labels.classification.tolist() == ["explicit_nonanswer", "explicit_nonanswer",
                                             "substantive_attempt", "uninterpretable", "substantive_attempt",
                                             "explicit_nonanswer", "substantive_attempt"]
    joined = attach(d, labels, refs)
    assert joined.classification.tolist()[0] == "blank" and joined.category.tolist()[0] == "blank"
    assert joined.Outcome.eq("0").all()


def test_external_labels_replace_rules_and_require_complete_coverage(tmp_path):
    d = pd.DataFrame({"CF (Question ID)": ["q", "q"], "text": ["idk", "stuff"],
                      "free_text": True, "Outcome": ["1", "0"]})
    refs = pd.DataFrame(columns=["qid", "role", "text"])
    labels = regex_labels(keys(d), refs)
    labels.loc[labels.text.eq("stuff"), "classification"] = "uninterpretable"
    p = tmp_path / "labels.csv"
    labels.to_csv(p, index=False)
    joined = attach(d, external_labels(p, keys(d)), refs)
    assert joined.category.tolist() == ["accepted_paraphrase", "uninterpretable"]
    assert joined.Outcome.tolist() == ["1", "0"]
    labels.iloc[:1].to_csv(p, index=False)
    with pytest.raises(ValueError, match="misses"):
        external_labels(p, keys(d))
    pd.concat([labels, labels]).to_csv(p, index=False)
    with pytest.raises(ValueError, match="Duplicate"):
        external_labels(p, keys(d))


def test_sparse_linear_fit_and_cluster_projection_match_dense():
    rng = np.random.default_rng(4)
    x = np.column_stack([np.ones(80), rng.normal(size=(80, 3))])
    y = x @ np.array([.4, .8, -.2, .1]) + rng.normal(size=80)*.2
    beta, H, _, gradient = fit_mean(sp.csr_matrix(x), y, "linear", np.full(4, .001))
    inverse = np.linalg.inv(x.T@x + .001*np.eye(4))
    np.testing.assert_allclose(beta, inverse@x.T@y)
    assert gradient < 1e-6
    students = np.repeat(np.arange(20), 4)
    questions = np.tile(np.arange(4), 20)
    g = rng.normal(size=(4, 3))
    observed = clustered_covariance(sp.csr_matrix(x), y-x@beta, H, g, students, questions)
    meat = np.zeros((4, 4))
    for codes, sign in [(students, 1), (questions, 1), (np.arange(80), -1)]:
        for code in np.unique(codes):
            m = codes == code
            score = x[m].T@(y-x@beta)[m]
            meat += sign*np.outer(score, score)
    np.testing.assert_allclose(observed, g.T@inverse@meat@inverse@g, atol=1e-10)


def test_logistic_fit_recovers_known_mean_and_accepts_fractions_and_boundaries():
    rng = np.random.default_rng(0)
    x = np.column_stack([np.ones(500), rng.normal(size=500)])
    y = expit(x@np.array([-.5, .7]))
    beta, _, _, gradient = fit_mean(sp.csr_matrix(x), y, "logistic", np.full(2, 1e-8))
    np.testing.assert_allclose(beta, [-.5, .7], atol=1e-6)
    y[0], y[1] = 0, 1
    assert np.isfinite(fit_mean(sp.csr_matrix(x), y, "logistic", np.full(2, 1e-8))[0]).all()
    assert gradient < 1e-6
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        fit_mean(sp.csr_matrix(x), y-1, "logistic", np.full(2, 1e-8))
