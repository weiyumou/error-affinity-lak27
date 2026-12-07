"""Strict-time histories, the session split, the ladder's designs and the paired evaluation."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/eval/part3"))
from prediction import (
    CONTROL,
    LADDER,
    MEASURES,
    NESTED,
    NO_RECENCY,
    STUDENT,
    evaluate,
    make_design,
    prepare,
    prior_history,
    prior_recent,
)


@pytest.fixture(autouse=True)
def small_scale(monkeypatch):
    """Let a question with two training errors define a z-scale, so eight rows are enough."""
    import observations
    monkeypatch.setattr(observations, "Z_SUPPORT", 2)


def transactions():
    """One student, one standard: a pre-test row, then seven learning rows over four sessions."""
    n = 8
    tx = pd.DataFrame({STUDENT: ["s"] * n, "Time": pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-02", "2025-01-03",
                                                                   "2025-01-04", "2025-01-05", "2025-01-06", "2025-01-07"]),
                       "Outcome": ["0", "0", "1", "0", "0", "1", "0", "1"],
                       "CF (Topic Text)": "k", "CF (Question Group)": "g", "CF (Question ID)": ["q"] * 4 + ["q2"] * 4,
                       "CF (Question Type)": "Short Answer", "CF (Stage)": ["pre-test"] + ["learning"] * 7,
                       "Session Id": ["s0", "s1", "s1", "s2", "s2", "s3", "s4", "s4"],
                       "CF (Assignment Day)": ["W1D1", "W1D1", "W1D1", "W1D2", "W1D2", "W2D1", "W2D2", "W2D2"],
                       "Condition Name": "wide", "Condition Name.1": "low", "Level (Course)": "c", "Input": "x",
                       "free_text": True, "classification": "substantive_attempt"})
    for column in MEASURES.values():
        tx[column] = np.arange(n, dtype=float)
    return tx


def test_strict_time_history_and_session_split():
    tx = transactions()
    d, hist, train, test, meta = prepare(tx, origin=2)
    assert hist.success.tolist() == [0, 0, 0, 1, 1, 1, 2, 2]
    assert hist.failure.tolist() == [0, 1, 1, 2, 3, 4, 4, 5]
    assert hist.opportunity.tolist() == (hist.success + hist.failure).tolist()
    assert d.session.tolist() == [0, 1, 1, 2, 2, 3, 4, 4]   # the pre-test sits before session 1
    assert train.tolist() == [False, True, True, True, True, False, False, False]
    assert test.tolist() == [False] * 5 + [True] * 3
    assert meta["train_rows"] == 4 and meta["test_rows"] == 3
    # Changing the future changes nothing earlier, and the scaling is from training rows only.
    tx.loc[5:, "Outcome"] = "1"
    tx.loc[5:, list(MEASURES.values())] = 999
    changed_d, changed, _, _, _ = prepare(tx, origin=2)
    pd.testing.assert_frame_equal(hist.iloc[:6], changed.iloc[:6])
    z = [f"z:{name}" for name in MEASURES]
    pd.testing.assert_frame_equal(d.loc[train, z], changed_d.loc[train, z])


def test_design_vocabulary_and_scaling_train_only():
    tx, hist, train, _, _ = prepare(transactions(), origin=2)
    designs, extras, scales = make_design(tx, hist, train, True)
    assert set(designs) == {*LADDER, NO_RECENCY}
    tx.loc[~train, "CF (Topic Text)"] = "unseen"
    tx.loc[~train, STUDENT] = "new_student"
    hist.loc[~train] = 10000
    changed, _, changed_scales = make_design(tx, hist, train, True)
    for rung in LADDER:
        assert designs[rung].columns == changed[rung].columns
        np.testing.assert_array_equal(designs[rung].matrix[train].toarray(), changed[rung].matrix[train].toarray())
    pd.testing.assert_series_equal(scales, changed_scales)
    assert designs["AFM"].n_params < designs["PFA"].n_params < designs[CONTROL].n_params
    assert extras["Jev closeness"].matrix.shape[1] == 1 and extras[NESTED].matrix.shape[1] == 2


def test_paired_losses_identical_predictions_have_zero_interval():
    tx, _, _, test, _ = prepare(transactions(), origin=2)
    t = tx.loc[test].reset_index(drop=True)
    p = np.linspace(.2, .8, len(t))
    predictions = dict.fromkeys(LADDER, p) | {"Jev closeness": p.copy()}
    metrics = evaluate(predictions, t, {"all": np.ones(len(t), bool)}, 50, 0)
    np.testing.assert_array_equal(metrics[["delta_log_loss", "delta_ci_low", "delta_ci_high"]], 0)
    assert metrics.n.eq(len(t)).all()


def test_timestamp_ties_are_invariant_to_file_order():
    tx = transactions()
    _, original, _, _, _ = prepare(tx, origin=2)
    _, swapped, _, _, _ = prepare(tx.iloc[[0, 2, 1, 3, 4, 5, 6, 7]], origin=2)
    pd.testing.assert_frame_equal(original, swapped)


def test_prior_recent_takes_the_last_strictly_earlier_error():
    tx = pd.DataFrame({STUDENT: "s", "kc": "k", "Time": pd.to_datetime(
        ["2025-01-01", "2025-01-02", "2025-01-02", "2025-01-03", "2025-01-04"])})
    scores = pd.DataFrame({"m": [1., 3., 5., 0., 9.]})
    eligible = pd.Series([True, True, True, False, True])
    got = prior_recent(tx, scores, eligible, [STUDENT, "kc"]).m
    # Row 0 has nothing earlier. Rows 1 and 2 see row 0 but not each other. Row 3 sees the
    # mean of the tied pair, and row 4 sees it too, because 01-03 carried no eligible error.
    assert got.tolist() == [0, 1, 1, 4, 4]
    swapped = prior_recent(tx, scores.iloc[[0, 2, 1, 3, 4]].reset_index(drop=True), eligible, [STUDENT, "kc"]).m
    assert swapped.tolist() == got.tolist()
    # The moving average runs over timestamps: at 01-03 the errors at 01-01 and 01-02 weigh
    # d and 1, and 01-03 itself, without an error, advances the clock for 01-04 but changes
    # nothing after renormalization. Decay 0 is the last error.
    half = prior_recent(tx, scores, eligible, [STUDENT, "kc"], decay=.5).m
    assert np.allclose(half, [0, 1, 1, (.5 * 1 + 4) / 1.5, (.5 * 1 + 4) / 1.5])
    assert prior_recent(tx, scores, eligible, [STUDENT, "kc"], decay=0).m.tolist() == got.tolist()


def test_quality_is_zero_exactly_where_there_is_no_prior_error():
    tx, hist, _, _, _ = prepare(transactions(), origin=2)
    absent = tx.prior_eligible_errors.eq(0).to_numpy()
    assert hist.loc[absent, list(MEASURES)].eq(0).all().all()
    assert hist.loc[~absent, "Jev closeness"].ne(0).any()


def test_qgroup_quality_adds_its_own_count():
    tx, hist, train, _, _ = prepare(transactions(), origin=2, quality_kc="qgroup")
    assert "eligible_qgroup" in hist
    designs, _, _ = make_design(tx, hist, train, False, "qgroup")
    assert any(c.endswith("eligible_qgroup") for c in designs[CONTROL].columns)


def test_history_columns_are_independent():
    tx, _, _, _, _ = prepare(transactions(), origin=2)
    keys, n = [STUDENT, "CF (Topic Text)"], len(tx)
    a = pd.DataFrame({"a": np.ones(n)})
    b = pd.DataFrame({"b": np.arange(n, dtype=float)})
    pd.testing.assert_frame_equal(prior_history(tx, pd.concat([a, b], axis=1), keys),
                                  pd.concat([prior_history(tx, a, keys), prior_history(tx, b, keys)], axis=1))
