"""Check what the judge module does without a model: framing, parsing, and reliability."""

import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

SPEC = importlib.util.spec_from_file_location(
    "judge", Path(__file__).parents[1] / "scripts/prepare/llm_judge/judge_responses.py")
judge = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(judge)


def frozen_requests(tmp_path: Path, rows: list[dict]) -> Path:
    out = tmp_path / "input/response-labels-gemini/judges"
    (out / "raw").mkdir(parents=True)
    (out / "requests.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (out / "manifest.json").write_text(json.dumps(
        {"rubric_sha256": dict.fromkeys(judge.CONTEXTS, "x")}))
    return out


def request_row(i: int, text: str, qid: str = "q1", qgroup: str = "g1") -> dict:
    payload = {"format": "Short Answer", "question": "stem?", "response": text}
    return {"request_id": f"r{i}", "qid": qid, "qgroup": qgroup, "course": "c", "format": "Short Answer",
            "text": text, "norm": text.casefold(), "bucket": "other_wrong",
            "blind": json.dumps(payload), "keyed": json.dumps(payload | {"accepted_answers": ["a"]})}


def cached(request_id: str, classification: str | None, *, finish: str = "STOP",
           body: str | None = None, error: str | None = None) -> str:
    if error is not None:
        return json.dumps({"request_id": request_id, "error": error})
    text = body if body is not None else json.dumps(
        {"reason": "r", "classification": classification, "uncertainty_marker": False})
    return json.dumps({"request_id": request_id, "raw": {
        "candidates": [{"content": {"parts": [{"text": text}]}, "finish_reason": finish}]}})


RUBRICS = sorted((Path(__file__).parents[1] / "scripts/prepare/llm_judge/prompts").glob("*.toml"))


def test_every_shipped_rubric_withholds_the_key_from_the_blind_arm():
    for path in RUBRICS:
        rubric = judge.load_rubric(path)
        blind, keyed = rubric["prompts"]["blind"], rubric["prompts"]["keyed"]
        assert "accepted answers" not in blind.lower(), path.name
        assert keyed.startswith(blind) and "accepted answers" in keyed.lower(), path.name
        # Form must not be made to depend on the grade, and the schema must offer exactly
        # the categories the prose explains.
        assert re.search(r"not deciding whether the response is correct|not grading|not to grade", blind), path.name
        assert rubric["schema"]["properties"]["classification"]["enum"] == list(rubric["categories"])
        assert rubric["sha256"]["blind"] != rubric["sha256"]["keyed"]
        # A judge labels exactly the pipeline's three form classes; blank never reaches it.
        assert set(rubric["categories"]) == judge.classify.CLASSES - {"blank"}, path.name


def test_a_rubric_whose_schema_and_prose_disagree_is_refused(tmp_path):
    good = (tmp_path / "r.toml")
    good.write_text('categories = ["a_thing", "other_thing"]\n'
                    'system = """pick a_thing or other_thing"""\nkeyed_note = """note"""\n')
    assert judge.load_rubric(good)["categories"] == ("a_thing", "other_thing")
    bad = tmp_path / "bad.toml"
    bad.write_text('categories = ["a_thing", "never_explained"]\n'
                   'system = """pick a_thing"""\nkeyed_note = """note"""\n')
    try:
        judge.load_rubric(bad)
    except SystemExit as error:
        assert "never named in system" in str(error)
    else:
        raise AssertionError("a category the prompt never explains must not reach the schema")


def test_batch_and_interactive_responses_land_in_one_shape():
    # The SDK returns snake_case; the Batch API returns the REST payload in camelCase.
    camel = {"candidates": [{"content": {"parts": [{"text": "{}"}]}, "finishReason": "STOP"}],
             "modelVersion": "m", "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3,
                                                    "thoughtsTokenCount": 1}}
    snake = {"candidates": [{"content": {"parts": [{"text": "{}"}]}, "finish_reason": "STOP"}],
             "model_version": "m", "usage_metadata": {"prompt_token_count": 7, "candidates_token_count": 3,
                                                      "thoughts_token_count": 1}}
    assert judge.as_cache_raw(camel) == judge.as_cache_raw(snake) == snake


def test_an_arm_refuses_calls_made_under_a_different_rubric(tmp_path):
    out = frozen_requests(tmp_path, [request_row(0, "a")])
    (out / "manifest.json").write_text(json.dumps(
        {"rubric_sha256": {c: judge.RUBRIC["sha256"][c] for c in judge.CONTEXTS}}))
    first = judge.open_arm(out, "gemini-2.5-pro", "blind", 0.0)
    assert first["rubric_sha256"] == judge.RUBRIC["sha256"]["blind"]
    assert judge.open_arm(out, "gemini-2.5-pro", "blind", 0.0)["rubric_sha256"] == first["rubric_sha256"]
    edited = tmp_path / "edited.toml"
    edited.write_text('categories = ["substantive_attempt", "uninterpretable"]\n'
                      'system = """say substantive_attempt or uninterpretable"""\nkeyed_note = """k"""\n')
    was = judge.RUBRIC
    judge.RUBRIC = judge.load_rubric(edited)
    try:
        judge.open_arm(out, "gemini-2.5-pro", "blind", 0.0)
    except SystemExit as error:
        assert "rubric_sha256" in str(error)
    else:
        raise AssertionError("an edited rubric must not append to an arm sent under another")
    finally:
        judge.RUBRIC = was


def test_prepare_sends_every_ever_wrong_string_as_typed_in_a_shuffled_order(tmp_path, monkeypatch):
    questions = {f"q{i}": {"qid": f"q{i}", "stem": f"stem {i}", "references": ["ref"], "qgroup": f"g{i}"}
                 for i in range(40)}
    rows = []
    for i in range(40):
        for text, n_correct in [("Alpha", 0), ("alpha", 0), ("beta", 1)]:
            rows.append({"qid": f"q{i}", "type": "Short Answer", "course": "c", "qgroup": f"g{i}",
                         "role": "response", "text": text, "n": 1.0, "n_correct": float(n_correct),
                         "bucket": "other_wrong", "overlap": False})
    monkeypatch.setattr(judge.frame, "load", lambda root: (questions, pd.DataFrame(rows)))
    (tmp_path / "input").mkdir()
    (tmp_path / "input/candidates.parquet").write_bytes(b"x")
    (tmp_path / "input/questions.jsonl").write_bytes(b"x")
    judge.prepare(tmp_path, seed=0, force=True)
    got = [json.loads(line) for line in (tmp_path / "input/response-labels-gemini/judges/requests.jsonl").read_text().splitlines()]
    # "Alpha" and "alpha" are two scored strings, so two requests; the graded-correct string is out of scope.
    assert len(got) == 80 and {r["text"] for r in got} == {"Alpha", "alpha"}
    assert len({r["request_id"] for r in got}) == 80
    assert [r["qid"] for r in got] != sorted(r["qid"] for r in got), "order must not follow the question"
    assert "accepted_answers" not in got[0]["blind"] and "accepted_answers" in got[0]["keyed"]


def test_the_unit_is_the_string_as_typed(tmp_path, monkeypatch):
    questions = {"q1": {"qid": "q1", "stem": "stem", "references": ["ref"], "qgroup": "g1"}}
    cands = pd.DataFrame([
        {"qid": "q1", "type": "Short Answer", "course": "c", "qgroup": "g1", "role": "response",
         "text": text, "n": n, "n_correct": 0.0, "bucket": "other_wrong", "overlap": False}
        for text, n in [("Transcription", 2.0), ("transcription", 9.0), ("TRANSCRIPTION", 1.0)]])
    monkeypatch.setattr(judge.frame, "load", lambda root: (questions, cands))
    (tmp_path / "input").mkdir()
    for name in ("candidates.parquet", "questions.jsonl"):
        (tmp_path / "input" / name).write_bytes(b"x")
    judge.prepare(tmp_path, seed=0, force=True)
    kept = [json.loads(line) for line in (tmp_path / "input/response-labels-gemini/judges/requests.jsonl").read_text().splitlines()]
    assert sorted(r["text"] for r in kept) == ["TRANSCRIPTION", "Transcription", "transcription"]
    assert len({r["request_id"] for r in kept}) == 3, "each variant needs its own request id"


def test_unreadable_responses_stay_failures(tmp_path):
    out = frozen_requests(tmp_path, [request_row(i, t) for i, t in enumerate(["a", "b", "c", "d", "e"])])
    (out / "raw/m.blind.jsonl").write_text("\n".join([
        cached("r0", "substantive_attempt"),
        cached("r1", None, finish="MAX_TOKENS"),
        cached("r2", None, body='{"reason": "r", "classification": "nonsense", "uncertainty_marker": false}'),
        cached("r3", None, body="not json"),
        cached("r4", None, error="ServerError: 503"),
    ]) + "\n")
    parsed = judge.parse_arm(out, "m", "blind").set_index("request_id")
    assert parsed.loc["r0", "classification"] == "substantive_attempt"
    assert parsed.loc[["r1", "r2", "r3", "r4"], "classification"].isna().all()
    assert parsed.loc[["r1", "r2", "r3", "r4"], "failure"].notna().all()
    assert "MAX_TOKENS" in parsed.loc["r1", "failure"] and "503" in parsed.loc["r4", "failure"]


def test_agreement_uses_complete_cases_and_separates_perfect_from_chance(tmp_path):
    labels = ["substantive_attempt"] * 8 + ["explicit_nonanswer", "uninterpretable"]
    rows = [request_row(i, f"t{i}", qid=f"q{i}", qgroup=f"g{i}") for i in range(10)]
    out = frozen_requests(tmp_path, rows)
    agree = [cached(f"r{i}", c) for i, c in enumerate(labels)]
    # One arm differs on the two rare labels; a third fails on a row nobody else fails on.
    swapped = list(labels)
    swapped[8], swapped[9] = "uninterpretable", "explicit_nonanswer"
    (out / "raw/gemini-2.5-pro.blind.jsonl").write_text("\n".join(agree) + "\n")
    (out / "raw/gemini-2.5-pro.keyed.jsonl").write_text("\n".join(agree) + "\n")
    (out / "raw/gemini-3.8-flash.blind.jsonl").write_text(
        "\n".join(cached(f"r{i}", c) for i, c in enumerate(swapped)) + "\n")
    (out / "raw/gemini-3.8-flash.keyed.jsonl").write_text(
        "\n".join([*agree[:9], cached("r9", None, error="boom")]) + "\n")
    judge.agreement(tmp_path, n_boot=25, seed=0)
    pairwise = pd.read_csv(out / "agreement/pairwise_kappa.csv").set_index(["arm_a", "arm_b"])
    assert (pairwise.n == 9).all(), "the failed row must leave every comparison, not just its own"
    assert pairwise.loc[("gemini-2.5-pro:blind", "gemini-2.5-pro:keyed"), "kappa"] == 1.0
    assert pairwise.loc[("gemini-2.5-pro:blind", "gemini-3.8-flash:blind"), "kappa"] < 1.0
    fleiss = pd.read_csv(out / "agreement/fleiss_kappa.csv").set_index("set")
    assert 0 < fleiss.loc["all arms", "fleiss_kappa"] < 1
    shares = pd.read_csv(out / "agreement/category_shares.csv", index_col=0)
    assert shares.notna().all().all() and shares.sum().round(4).eq(1).all()


def test_export_keeps_one_label_per_typed_string_by_default(tmp_path, monkeypatch):
    questions = {"q1": {"qid": "q1", "stem": "stem", "references": ["ref"], "qgroup": "g1"}}
    cands = pd.DataFrame([
        {"qid": "q1", "type": "Short Answer", "course": "c", "qgroup": "g1", "role": "response",
         "text": t, "n": 1.0, "n_correct": 0.0, "bucket": "other_wrong", "overlap": False}
        for t in ("Alpha", "alpha")])
    monkeypatch.setattr(judge.frame, "load", lambda root: (questions, cands))
    out = frozen_requests(tmp_path, [request_row(0, "Alpha"), request_row(1, "alpha")])
    cands.to_parquet(tmp_path / "input/candidates.parquet", index=False)   # the set records its hash
    (out / "raw/gemini-2.5-pro.keyed.jsonl").write_text("\n".join([
        cached("r0", "explicit_nonanswer"), cached("r1", "substantive_attempt")]) + "\n")
    judge.export(tmp_path, "gemini-2.5-pro:keyed")
    dest = tmp_path / "input/response-labels-gemini/pro-2_5-keyed"   # the arm's own label set
    written = pd.read_parquet(dest / "judged.parquet").set_index("text")
    # Each typed string carries its own judgment; nothing is copied between variants.
    assert written.loc["Alpha", "classification"] == "explicit_nonanswer"
    assert written.loc["alpha", "classification"] == "substantive_attempt"
    # Export also builds the label set, complete over the ever-wrong strings, naming the arm.
    labels, meta = judge.classify.load_labels(tmp_path, dest)
    assert meta["labeler"] == "gemini" and meta["set"] == "gemini-pro-2_5-keyed"
    assert meta["arm"] == "gemini-2.5-pro:keyed" and "export --arm gemini-2.5-pro:keyed" in meta["rebuild"]
    assert sorted(labels.text) == ["Alpha", "alpha"]


def test_export_refuses_to_publish_a_label_set_with_unreadable_rows(tmp_path, monkeypatch):
    questions = {"q1": {"qid": "q1", "stem": "s", "references": ["ref"], "qgroup": "g1"}}
    cands = pd.DataFrame([{"qid": "q1", "type": "Short Answer", "course": "c", "qgroup": "g1",
                           "role": "response", "text": "Alpha", "n": 1.0, "n_correct": 0.0,
                           "bucket": "other_wrong", "overlap": False}])
    monkeypatch.setattr(judge.frame, "load", lambda root: (questions, cands))
    out = frozen_requests(tmp_path, [request_row(0, "Alpha")])
    (out / "raw/gemini-2.5-pro.keyed.jsonl").write_text(cached("r0", None, finish="SAFETY") + "\n")
    try:
        judge.export(tmp_path, "gemini-2.5-pro:keyed")
    except SystemExit as error:
        assert "unreadable" in str(error)
    else:
        raise AssertionError("a label set with unreadable rows must not be written")
