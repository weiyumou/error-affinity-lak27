"""Check the design clock, session order and stage filtering of the shared episode builder."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/eval/shared"))
sys.path.insert(0, str(Path(__file__).parents[1] / "scripts/prepare"))
from observations import encounters


def test_design_clock_sessions_and_stage_filtering():
    rows = []
    days = {"one": "W1D1", "two": "W1D2", "three": "W2D1"}   # the assignment day of each recorded session
    for i, (minute, item, group, session, stage, spacing) in enumerate([
        (0, "a", "g", "one", "pre-test", "wide"), (1, "a", "g", "one", "learning", "narrow"),
        (2, "b", "g", "one", "learning", "narrow"), (3, "a", "g", "one", "learning", "narrow"),
        (4000, "c", "h", "two", "learning", "wide"), (9000, "c", "h", "three", "learning", "wide"),
    ]):
        rows.append({"Anon Student Id": "s", "CF (Stage)": stage, "Session Id": session,
                     "CF (Assignment Day)": days[session],
                     "CF (Question ID)": item, "CF (Question Group)": group, "CF (Topic Text)": "std",
                     "Condition Name": spacing, "Condition Name.1": "low",
                     "Time": str(pd.Timestamp("2025-01-01") + pd.Timedelta(minutes=minute)),
                     "Input": "x", "CF (Question Type)": "Fill in Blank", "original_i": i})
    out = encounters(pd.DataFrame(rows)).reset_index(drop=True)
    assert out.session.tolist() == [1, 1, 1, 2, 3]
    assert out.study_session.tolist() == [1, 1, 1, 2, 3]
    assert out.repetition.tolist() == [1, 2, 3, 1, 2]
    assert out.trial.tolist() == [1, 2, 3, 4, 5]
    assert out.condition.tolist() == ["massed, low variability"] * 3 + ["spaced, low variability"] * 2
    assert out.same_session_item_repeat.tolist() == [False, False, True, False, False]
    assert out.previous_same_item_gap_seconds.iloc[2] == 120
    assert out.text.tolist() == ["x"] * 5 and out.free_text.all()
