"""Independent Gemini labels for response form, one label per question/response string.

The response-form taxonomy names three kinds of nonblank
text -- a substantive attempt, an explicit non-answer, and uninterpretable or off-task
text. `classify_responses.py` supplies a regex for them; this file supplies an external
instrument that can replace it
and, because several judges label the same strings, can say how reproducible the labels
are before the paper rests a category on them.

Two contexts are run for every model. `blind` shows the question and the response only;
`keyed` adds the accepted answers. Whether a response *attempts* an answer should not
depend on whether it resembles the key, so the blind-versus-keyed difference is the
measurement the design is after, not an incidental setting. Neither context is shown a
grade, a quality score, a student, or how often the string was typed.

Run in order:

    prepare    freeze the request set: one request per (question, string) as typed
    status     what every arm has cached, what it cost so far, and what finishing it costs
    judge      send one arm -- a model crossed with a context -- with a resumable cache
    submit     queue one arm through the Batch API instead, at half the token price
    collect    pull finished batch jobs into the same cache `judge` writes
    export     one arm as a label set of its own, under response-labels-gemini/<arm>/
    agreement  interrater reliability across arms, and the blind/keyed comparison

`judge` and `submit` are the only commands that spend money; `prepare` prints what each arm
will cost before anything is sent, and `--limit` runs a handful of requests first. The frozen
request order is a seeded shuffle, so the first N requests are a simple random sample of the
scope: running every arm with `--limit N` and one arm without a limit buys a reliability
estimate on N strings and a label set covering all of them.

`submit` bills half of what `judge` bills for the same calls and returns within 24 hours
instead of minutes. Its results land in the same cache in the same shape, so an arm can be
part interactive and part batch, and nothing downstream can tell which.

The rubric lives in `prompts/`, not in this file, so it can be edited without touching
code. The default, `response_form_rubric.teacher.toml`, is the one the paper's labels came
from; `--rubric` sends another. An arm records the rubric that produced it and refuses
to accept calls under a different one.

Usage:
    python scripts/prepare/llm_judge/judge_responses.py prepare [results]
    python scripts/prepare/llm_judge/judge_responses.py judge [results] --arm gemini-2.5-pro:blind [--limit 20]
    python scripts/prepare/llm_judge/judge_responses.py submit [results] --arm gemini-2.5-pro:blind
    python scripts/prepare/llm_judge/judge_responses.py collect [results] [--wait]
    python scripts/prepare/llm_judge/judge_responses.py export [results] --arm gemini-2.5-pro:keyed   # -> response-labels-gemini/pro-2_5-keyed/
    python scripts/prepare/llm_judge/judge_responses.py agreement [results]
"""

import argparse
import asyncio
import contextlib
import hashlib
import itertools
import json
import os
import re
import sys
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

sys.path.insert(0, str(Path(__file__).parents[1]))   # scripts/prepare/: the frame and the labels
import build_frames as frame
import classify_responses as classify
from build_frames import normalize

LABELER = "gemini"                               # every arm exports to a set under this labeler
DIR = f"input/response-labels-{LABELER}/judges"  # the instrument's cache lives beside the sets it produces
FREE_TEXT = frame.FREE_TEXT
CONTEXTS = ("blind", "keyed")
# Priced per 1M tokens on the paid tier, prompts under 200k, as of 2026-09-21. `judge`
# reports the billed token counts it actually saw, so a stale entry changes the estimate
# printed before a run and never the number reported after one.
MODELS = {
    "gemini-2.5-pro":        {"input": 1.25, "output": 10.00, "thinking": {"thinking_budget": 128}},
    "gemini-3.1-pro-preview": {"input": 2.00, "output": 12.00, "thinking": {"thinking_level": "low"}},
    "gemini-3.8-flash":      {"input": 0.75, "output": 3.75, "thinking": {"thinking_level": "low"}},
}
RETRIES, BACKOFF = 5, 2.0     # transport and rate-limit failures only; never a bad answer
RUBRIC_PATH = Path(__file__).parent / "prompts" / "response_form_rubric.teacher.toml"
BATCH_POLL = 60               # seconds between batch job state checks
BATCH_DISCOUNT = 0.5          # the Batch API bills input and output at half the interactive rate


def load_rubric(path: Path = RUBRIC_PATH) -> dict:
    """The rubric as sent, read from a file so it can be edited without touching the code.

    `categories` is the closed set the model chooses from and drives the response schema's
    enum, so a name there that never appears in the prose would put a category in the schema
    that the model is never told how to use. That is checked here rather than discovered in
    the labels. The two prompts are returned already assembled, with their hashes, because
    what is hashed has to be the exact bytes sent and nothing appended afterwards.
    """
    spec = tomllib.loads(path.read_text())
    missing = {k for k in ("categories", "system", "keyed_note") if k not in spec}
    if missing:
        raise SystemExit(f"{path}: missing {sorted(missing)}")
    categories = tuple(spec["categories"])
    if len(categories) < 2 or len(set(categories)) != len(categories):
        raise SystemExit(f"{path}: categories must be two or more distinct names")
    unexplained = [c for c in categories if c not in spec["system"]]
    if unexplained:
        raise SystemExit(f"{path}: {unexplained} are in categories but never named in system")
    prompts = {"blind": spec["system"], "keyed": spec["system"] + "\n" + spec["keyed_note"]}
    return {"path": path, "categories": categories, "prompts": prompts,
            "sha256": {c: hashlib.sha256(t.encode()).hexdigest() for c, t in prompts.items()},
            "schema": {
                "type": "object",
                "properties": {
                    "reason": {"type": "string"},
                    "classification": {"type": "string", "enum": list(categories)},
                    "uncertainty_marker": {"type": "boolean"},
                },
                "required": ["reason", "classification", "uncertainty_marker"],
                "propertyOrdering": ["reason", "classification", "uncertainty_marker"]}}


RUBRIC = load_rubric()        # main() swaps this when --rubric names another file


def system_prompt(context: str) -> str:
    """The system instruction for one context, exactly as sent."""
    return RUBRIC["prompts"][context]


def arm_name(model: str, context: str) -> str:
    return f"{model}:{context}"


def set_name(model: str, context: str) -> str:
    """The label set an arm exports to: ``gemini-3.8-flash:blind`` -> ``flash-3_8-blind``."""
    m = re.fullmatch(r"gemini-(\d+\.\d+)-(.+)", model)
    if m is None:
        raise SystemExit(f"cannot name a label set for {model!r}: expected gemini-<version>-<family>")
    return f"{m[2]}-{m[1].replace('.', '_')}-{context}"


def prepare(root: Path, seed: int, force: bool):
    """Freeze one request per (question, string) as typed; print what each arm will cost.

    The unit is the string the student typed, which is the frame's unit and the unit every
    downstream join uses, so a label describes the response as written rather than a form of
    it chosen here: `Uterus` and `uterus` are two requests, as they are two scored strings.
    Nothing sends text no student typed. The payload carries the format, the question and
    the response, as JSON, so text that looks like an instruction arrives as a value.
    """
    questions, cands = frame.load(root)
    # The scope is the label set's: strings the platform graded wrong at least once. The
    # always-accepted ones are correct answers whose category the grade decides.
    responses = cands[cands.role.eq("response") & cands.type.isin(FREE_TEXT)
                      & cands.n_correct.lt(cands.n)].copy()
    responses["norm"] = responses.text.map(normalize)
    picked = responses.sort_values(["qid", "text"]).reset_index(drop=True)
    out = frame.out_dir(root, DIR)
    path = out / "requests.jsonl"
    if path.exists() and not force:
        raise SystemExit(f"{path} exists; judged arms are keyed to it -- pass --force to rebuild")
    records = []
    for row in picked.itertuples():
        q = questions[row.qid]
        payload = {"format": row.type, "question": q["stem"], "response": row.text}
        keyed = {**payload, "accepted_answers": q["references"], "response": row.text}
        records.append({
            "qid": row.qid, "qgroup": row.qgroup, "course": row.course, "format": row.type,
            "request_id": hashlib.sha256(f"{row.qid}\x00{row.text}".encode()).hexdigest()[:20],
            "text": row.text, "norm": row.norm, "bucket": row.bucket,
            "blind": json.dumps(payload, ensure_ascii=False),
            "keyed": json.dumps(keyed, ensure_ascii=False)})
    if len({r["request_id"] for r in records}) != len(records):
        raise SystemExit("request id collision")
    # Frozen in a seeded shuffle rather than by question. An arm is sent in file order, so
    # a --limit probe, an interrupted run and a rate-limited afternoon all cover the courses
    # and formats evenly instead of finishing one question before starting the next.
    records = [records[i] for i in np.random.default_rng(seed).permutation(len(records))]
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    manifest = {"version": 1, "scope": "ever-wrong", "seed": seed,
                "requests": len(records),
                "questions": picked.qid.nunique(), "qgroups": picked.qgroup.nunique(),
                "transactions": int(responses.n.sum()),
                "frame_sha256": hashlib.sha256((root / "input/candidates.parquet").read_bytes()).hexdigest(),
                "questions_sha256": hashlib.sha256((root / "input/questions.jsonl").read_bytes()).hexdigest(),
                "requests_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rubric_sha256": {c: hashlib.sha256(system_prompt(c).encode()).hexdigest() for c in CONTEXTS},
                "schema": RUBRIC["schema"], "models": list(MODELS), "contexts": list(CONTEXTS),
                "prepared_utc": datetime.now(UTC).isoformat()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(records)} requests, one per string as typed -> {path}")
    print(picked.groupby(["type", "bucket"]).size().unstack(fill_value=0).to_string())
    estimate(records)


def estimate(records: list[dict]):
    """Per-arm cost at four characters per token, printed before anything is sent.

    A rough count is enough to choose a scope; `judge` reports the billed counts, which are
    the ones that go in the manifest. Output is assumed to be the reason plus two fields
    plus whatever thinking the model does at its lowest setting -- the term this cannot
    pin down, and the reason a --limit probe comes before a full arm.
    """
    rows = []
    for model, price in MODELS.items():
        for context in CONTEXTS:
            chars = sum(len(system_prompt(context)) + len(r[context]) for r in records)
            tin, tout = chars / 4, 60 * len(records)
            rows.append({"arm": arm_name(model, context), "requests": len(records),
                         "Mtok_in": round(tin / 1e6, 2), "Mtok_out_assumed": round(tout / 1e6, 2),
                         "USD": round(tin / 1e6 * price["input"] + tout / 1e6 * price["output"], 2)})
    table = pd.DataFrame(rows)
    print(f"\nestimated cost, 4 chars/token and 60 output tokens per call:\n{table.to_string(index=False)}")
    print(f"all six arms: ${table.USD.sum():.2f} interactive, "
          f"${BATCH_DISCOUNT * table.USD.sum():.2f} through `submit` with a slower return")


def arm_paths(out: Path, model: str, context: str) -> tuple[Path, Path]:
    """Where an arm's cached responses and its identity live."""
    raw = frame.out_dir(out, "raw")
    return raw / f"{model}.{context}.jsonl", raw / f"{model}.{context}.meta.json"


def open_arm(out: Path, model: str, context: str, temperature: float) -> dict:
    """Record what this arm is being produced under, or check that it has not changed.

    The rubric is a file the user edits, so an arm has to carry the one it was sent under.
    Without that, editing the prompt halfway through would leave a cache whose first half and
    second half answer different questions, and nothing downstream could tell. On the first
    send the identity is written; afterwards it is compared, and a mismatch stops the run
    rather than appending. Arms sent before identities existed adopt the frozen manifest's
    hash, which is the rubric they demonstrably ran under.
    """
    cache, meta_path = arm_paths(out, model, context)
    identity = {"model": model, "context": context, "temperature": temperature,
                "rubric_path": str(RUBRIC["path"]), "rubric_sha256": RUBRIC["sha256"][context],
                "categories": list(RUBRIC["categories"]), "thinking": MODELS[model]["thinking"],
                "schema_sha256": hashlib.sha256(json.dumps(RUBRIC["schema"], sort_keys=True).encode()).hexdigest()}
    if meta_path.exists():
        was = json.loads(meta_path.read_text())
        drifted = {k for k in identity if k != "rubric_path" and was.get(k) != identity[k]}
        if drifted:
            raise SystemExit(
                f"{arm_name(model, context)} was produced under a different {sorted(drifted)}; "
                f"its cache holds {len(read_cache(cache)) if cache.exists() else 0} calls. "
                "Send the new setting to a fresh results root rather than mixing them.")
        return was
    if cache.exists() and read_cache(cache):
        frozen = json.loads((out / "manifest.json").read_text())["rubric_sha256"][context]
        if frozen != RUBRIC["sha256"][context]:
            raise SystemExit(f"{arm_name(model, context)} has calls from a rubric that is not the "
                             f"current one ({frozen[:12]} vs {RUBRIC['sha256'][context][:12]})")
    meta_path.write_text(json.dumps(identity | {"first_sent_utc": datetime.now(UTC).isoformat()}, indent=2))
    return identity


def as_cache_raw(raw: dict) -> dict:
    """One response in the shape the cache stores, from either naming convention.

    `to_json_dict()` gives snake_case; the Batch API returns the REST payload in camelCase.
    Everything downstream reads one shape, so the conversion happens here, once, rather than
    in every reader.
    """
    pairs = [("candidates", "candidates"), ("model_version", "modelVersion"),
             ("usage_metadata", "usageMetadata")]
    out = {snake: raw[snake] if snake in raw else raw[camel]
           for snake, camel in pairs if snake in raw or camel in raw}
    for candidate in out.get("candidates") or []:
        if "finishReason" in candidate:
            candidate["finish_reason"] = candidate.pop("finishReason")
        for part in (candidate.get("content") or {}).get("parts") or []:
            part.pop("thoughtSignature", None)     # opaque, long, and read by nothing here
    usage = out.get("usage_metadata") or {}
    for snake, camel in (("prompt_token_count", "promptTokenCount"),
                         ("candidates_token_count", "candidatesTokenCount"),
                         ("thoughts_token_count", "thoughtsTokenCount")):
        if camel in usage:
            usage[snake] = usage.pop(camel)
    return out


def api_key() -> str:
    """GEMINI_API_KEY from the environment, or read -- never executed -- out of .env."""
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            name, sep, value = line.partition("=")
            if sep and name.strip() in {"GEMINI_API_KEY", "GOOGLE_API_KEY"} and value.strip():
                return value.strip().strip("\"'")
    if not key:
        raise SystemExit("set GEMINI_API_KEY; no request was sent")
    return key


async def run_arm(out: Path, model: str, context: str, limit: int, concurrency: int, temperature: float):
    """Send the arm's pending requests concurrently, appending each response as it lands.

    The cache is the record: a request already in it is never re-sent, so an interrupted
    arm resumes, and a failure is written as a failure rather than retried into a label.
    """
    from google import genai
    from google.genai import types
    from tqdm.asyncio import tqdm as tqdm_async

    open_arm(out, model, context, temperature)
    requests = [json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines()]
    cache_path, _ = arm_paths(out, model, context)
    done = set()
    if cache_path.exists():
        for line in cache_path.read_text().splitlines():
            done.add(json.loads(line)["request_id"])
    pending = [r for r in requests if r["request_id"] not in done][:limit]
    if not pending:
        print(f"{arm_name(model, context)}: {len(done)}/{len(requests)} cached, nothing to send")
        return
    client = genai.Client(api_key=api_key())
    config = types.GenerateContentConfig(
        system_instruction=system_prompt(context), temperature=temperature,
        response_mime_type="application/json", response_json_schema=RUBRIC["schema"],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        thinking_config=types.ThinkingConfig(**MODELS[model]["thinking"]))
    gate = asyncio.Semaphore(concurrency)
    lock = asyncio.Lock()
    stream = cache_path.open("a")
    usage = []

    async def send(request):
        """One call, retried only for transport and rate limits, then written down either way.

        A retry loop that also caught a refusal or a truncation would keep asking until the
        model produced something parseable, which is a different instrument from the one the
        rubric describes. Those come back once and are recorded as failures.
        """
        async with gate:
            record = {"request_id": request["request_id"], "utc": datetime.now(UTC).isoformat()}
            for attempt in range(RETRIES):
                try:
                    rsp = await client.aio.models.generate_content(
                        model=model, contents=request[context], config=config)
                    record["raw"] = as_cache_raw(rsp.to_json_dict())
                    # A call that failed and then succeeded is not a failure. Keep how many
                    # attempts it took -- that is the rate-limit signal -- and drop the error,
                    # so "has no raw" is the one definition of failure the whole file uses.
                    record.pop("error", None)
                    record["attempts"] = attempt + 1
                    break
                except Exception as error:                   # one failed call must not sink the arm
                    record["error"] = f"{type(error).__name__}: {error}"[:500]
                    transient = getattr(error, "code", None) in (408, 429, 500, 502, 503, 504)
                    if attempt == RETRIES - 1 or not (transient or isinstance(error, TimeoutError)):
                        break
                    await asyncio.sleep(BACKOFF * 2 ** attempt * (0.5 + np.random.random()))
            async with lock:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                meta = record.get("raw", {}).get("usage_metadata") or {}
                if meta:
                    usage.append((meta.get("prompt_token_count") or 0,
                                  meta.get("candidates_token_count") or 0,
                                  meta.get("thoughts_token_count") or 0))
            return record

    try:
        await tqdm_async.gather(*(send(r) for r in pending), desc=arm_name(model, context))
    finally:
        stream.close()
    tin, tout, think = (np.mean([u[i] for u in usage]) if usage else 0 for i in range(3))
    price = MODELS[model]
    per_call = (tin * price["input"] + (tout + think) * price["output"]) / 1e6
    cached = read_cache(cache_path)
    retried = sum(r.get("attempts", 1) > 1 for r in cached)
    print(f"\n{arm_name(model, context)}: {len(cached)}/{len(requests)} cached, "
          f"{sum('raw' not in r for r in cached)} failed, {retried} succeeded after a retry")
    print(f"billed per call: prompt {tin:.0f}, answer {tout:.0f}, thinking {think:.0f} tokens "
          f"= ${per_call:.6f}; this arm in full = ${per_call * len(requests):.2f}")


def read_cache(path: Path) -> list[dict]:
    """Cached records, tolerating a half-written final line while an arm is still sending."""
    records = []
    for line in path.read_text().splitlines():
        # A JSONDecodeError here is only ever the last line, mid-flush, while an arm is sending.
        with contextlib.suppress(json.JSONDecodeError):
            records.append(json.loads(line))
    return records


def status(root: Path) -> pd.DataFrame:
    """Per-arm progress, billed spend so far, and what the rest of the arm would cost.

    Reads the caches, not the API, so it is free and safe to run against an arm that is still
    sending. Spend is summed from the tokens Google reported on each call, so it is what was
    billed rather than what `prepare` guessed; the projection assumes the calls still to come
    cost what the ones already made did.
    """
    out = root / DIR
    total = len((out / "requests.jsonl").read_text().splitlines())
    rows = []
    for model, context in itertools.product(MODELS, CONTEXTS):
        path = out / "raw" / f"{model}.{context}.jsonl"
        if not path.exists():
            continue
        records = read_cache(path)
        price, spend, tokens = MODELS[model], 0.0, [0, 0, 0]
        errors = batched = 0
        for record in records:
            meta = (record.get("raw") or {}).get("usage_metadata") or {}
            if "raw" not in record:
                errors += 1
            counts = [meta.get(k) or 0 for k in
                      ("prompt_token_count", "candidates_token_count", "thoughts_token_count")]
            tokens = [a + b for a, b in zip(tokens, counts)]
            discount = BATCH_DISCOUNT if record.get("via") == "batch" else 1.0
            batched += record.get("via") == "batch"
            spend += discount * (counts[0] * price["input"]
                                 + (counts[1] + counts[2]) * price["output"]) / 1e6
        # Batch records all carry the timestamp they were collected at, so they say nothing
        # about throughput; a rate over them would read as tens of thousands per second.
        stamps = sorted(r["utc"] for r in records if "utc" in r and r.get("via") != "batch")
        elapsed = ((datetime.fromisoformat(stamps[-1]) - datetime.fromisoformat(stamps[0])).total_seconds()
                   if len(stamps) > 1 else 0)
        done = len(records)
        rows.append({"arm": arm_name(model, context), "cached": done, "of": total,
                     "pct": round(100 * done / total, 1), "errors": errors, "batched": batched,
                     "tok_in": tokens[0], "tok_out": tokens[1] + tokens[2],
                     "spent": round(spend, 2),
                     "per_call": round(spend / done, 6) if done else 0.0,
                     "rest_of_arm": round(spend / done * (total - done), 2) if done else 0.0,
                     "req_per_s": round(len(stamps) / elapsed, 2) if elapsed else 0.0})
    return pd.DataFrame(rows)


def submit(out: Path, model: str, context: str, limit: int) -> None:
    """Queue an arm's pending requests through the Batch API, at half the token price.

    The same requests, the same rubric, the same schema; only the delivery differs. Google
    bills batch input and output at half the interactive rate and returns within 24 hours.
    Nothing is written to the arm's cache here -- `collect` does that once a job finishes --
    so a submitted job that never completes costs nothing downstream and leaves no partial
    labels behind. Requests already cached, or already inside a live job, are not resent.
    """
    from google import genai

    open_arm(out, model, context, 0.0)
    requests = [json.loads(line) for line in (out / "requests.jsonl").read_text().splitlines()]
    cache_path, _ = arm_paths(out, model, context)
    done = {r["request_id"] for r in read_cache(cache_path)} if cache_path.exists() else set()
    jobs_path = frame.out_dir(out, "batch") / "jobs.jsonl"
    jobs = read_cache(jobs_path) if jobs_path.exists() else []
    in_flight = {k for j in jobs if not j.get("collected") and (j["model"], j["context"]) == (model, context)
                 for k in j["request_ids"]}
    pending = [r for r in requests if r["request_id"] not in done and r["request_id"] not in in_flight][:limit]
    if not pending:
        print(f"{arm_name(model, context)}: nothing pending ({len(done)} cached, {len(in_flight)} in flight)")
        return
    payload = frame.out_dir(out, "batch") / f"{model}.{context}.{len(jobs)}.jsonl"
    with payload.open("w") as stream:
        for request in pending:
            stream.write(json.dumps({"key": request["request_id"], "request": {
                "contents": [{"parts": [{"text": request[context]}], "role": "user"}],
                "system_instruction": {"parts": [{"text": system_prompt(context)}]},
                "generation_config": {
                    "temperature": 0.0, "response_mime_type": "application/json",
                    "response_json_schema": RUBRIC["schema"],
                    "thinking_config": MODELS[model]["thinking"]}}}, ensure_ascii=False) + "\n")
    client = genai.Client(api_key=api_key())
    uploaded = client.files.upload(file=payload, config={"display_name": payload.name,
                                                         "mime_type": "application/jsonl"})
    job = client.batches.create(model=model, src=uploaded.name,
                                config={"display_name": f"response-form {arm_name(model, context)}"})
    with jobs_path.open("a") as stream:
        stream.write(json.dumps({"job": job.name, "model": model, "context": context,
                                 "requests": len(pending), "request_ids": [r["request_id"] for r in pending],
                                 "input_file": uploaded.name, "payload": str(payload),
                                 "submitted_utc": datetime.now(UTC).isoformat(),
                                 "collected": False}) + "\n")
    price = MODELS[model]
    print(f"{arm_name(model, context)}: queued {len(pending)} requests as {job.name} ({job.state})")
    print(f"estimate at the batch rate: "
          f"${BATCH_DISCOUNT * len(pending) * (820 * price['input'] + 120 * price['output']) / 1e6:.2f}; "
          "run `collect` once it finishes")


def collect(out: Path, wait: bool) -> None:
    """Pull every finished batch job into the arm cache `judge` writes, then mark it collected.

    A job is only ever collected once, and a request already in the cache is never overwritten,
    so collecting twice is harmless and an arm can be part interactive and part batch. A job
    that failed or expired is recorded as such and its requests simply become pending again.
    """
    from google import genai

    jobs_path = out / "batch" / "jobs.jsonl"
    if not jobs_path.exists():
        raise SystemExit(f"no batch jobs under {out / 'batch'}")
    jobs = read_cache(jobs_path)
    client = genai.Client(api_key=api_key())
    terminal = {"JOB_STATE_SUCCEEDED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED", "JOB_STATE_EXPIRED"}
    while True:
        states, pulled = {}, 0
        for record in jobs:
            if record.get("collected"):
                continue
            job = client.batches.get(name=record["job"])
            state = str(job.state).replace("JobState.", "")
            states[record["job"]] = state
            if state != "JOB_STATE_SUCCEEDED":
                if state in terminal:
                    record["collected"] = state           # its requests become pending again
                continue
            cache_path, _ = arm_paths(out, record["model"], record["context"])
            have = {r["request_id"] for r in read_cache(cache_path)} if cache_path.exists() else set()
            content = client.files.download(file=job.dest.file_name)
            with cache_path.open("a") as stream:
                for line in content.decode().splitlines():
                    if not line.strip():
                        continue
                    result = json.loads(line)
                    key = result.get("key")
                    if key in have:
                        continue
                    row = {"request_id": key, "utc": datetime.now(UTC).isoformat(), "via": "batch"}
                    if "response" in result:
                        row["raw"] = as_cache_raw(result["response"])
                    else:
                        row["error"] = json.dumps(result.get("error", result))[:500]
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                    have.add(key)
                    pulled += 1
            record["collected"] = "JOB_STATE_SUCCEEDED"
        jobs_path.write_text("".join(json.dumps(j) + "\n" for j in jobs))
        outstanding = [j for j in jobs if not j.get("collected")]
        for name, state in states.items():
            print(f"  {name}: {state}")
        print(f"collected {pulled} responses; {len(outstanding)} job(s) still running")
        if not wait or not outstanding:
            return
        time.sleep(BATCH_POLL)


def parse_arm(out: Path, model: str, context: str) -> pd.DataFrame:
    """One row per request: the label, or why the response could not be read as one.

    A refusal, a truncation or a schema violation stays a failure. Turning one into an
    `uninterpretable` label would hide a model that could not answer inside a category the
    paper reports as a property of student text.
    """
    requests = {json.loads(line)["request_id"]: json.loads(line)
                for line in (out / "requests.jsonl").read_text().splitlines()}
    path = out / "raw" / f"{model}.{context}.jsonl"
    rows = []
    for line in path.read_text().splitlines():
        record = json.loads(line)
        request = requests[record["request_id"]]
        base = {k: request[k] for k in ("request_id", "qid", "qgroup", "course", "format", "text", "norm", "bucket")}
        raw = record.get("raw") or {}
        candidates = raw.get("candidates") or []
        if "error" in record and "raw" not in record:
            candidates = []
        try:
            if "raw" not in record:
                raise ValueError(record.get("error", "no response"))
            if len(candidates) != 1 or candidates[0].get("finish_reason") != "STOP":
                raise ValueError(f"finish_reason={candidates[0].get('finish_reason') if candidates else None}")
            text = "".join(p.get("text", "") for p in candidates[0]["content"]["parts"] if not p.get("thought"))
            answer = json.loads(text)
            if (answer["classification"] not in RUBRIC["categories"]
                    or not isinstance(answer["uncertainty_marker"], bool)):
                raise ValueError("schema violation")
            rows.append(base | {"classification": answer["classification"],
                                "uncertainty_marker": answer["uncertainty_marker"],
                                "reason": str(answer.get("reason", "")), "failure": None})
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
            rows.append(base | {"classification": None, "uncertainty_marker": None,
                                "reason": None, "failure": str(error)[:200]})
    out_df = pd.DataFrame(rows)
    if out_df.request_id.duplicated().any():
        raise SystemExit(f"{path}: duplicate cached request ids")
    return out_df


def labels_table(out: Path) -> tuple[pd.DataFrame, list[str]]:
    """Every judged arm as one wide frame, one row per request, one column pair per arm."""
    arms, wide = [], None
    for model, context in itertools.product(MODELS, CONTEXTS):
        if not (out / "raw" / f"{model}.{context}.jsonl").exists():
            continue
        arm = arm_name(model, context)
        arms.append(arm)
        d = parse_arm(out, model, context)
        keep = d[["request_id", "classification", "uncertainty_marker"]].rename(
            columns={"classification": arm, "uncertainty_marker": f"{arm} uncertainty"})
        meta = d.drop(columns=["classification", "uncertainty_marker", "reason", "failure"])
        wide = meta.merge(keep, on="request_id") if wide is None else wide.merge(keep, on="request_id", how="outer")
    if wide is None:
        raise SystemExit(f"no judged arms under {out / 'raw'}")
    return wide, arms


def export(root: Path, arm: str):
    """Make one arm a label set of its own, ``response-labels-gemini/<arm>/``.

    The arm's verdicts go to ``judged.parquet`` in that folder, with the uncertainty marker
    and the frame's course, format and bucket beside each label, and ``classify_responses.build``
    turns them into the ``labels.parquet`` and ``metadata.json`` every analysis reads, naming
    the arm. Each arm is a set any analysis can take with ``--labels``, so two arms can be
    compared downstream as well as in `agreement`. One judged string, one label, one row.
    """
    out = root / DIR
    model, _, context = arm.partition(":")
    if model not in MODELS or context not in CONTEXTS:
        raise SystemExit(f"--arm must be model:context, one of {[arm_name(m, c) for m in MODELS for c in CONTEXTS]}")
    judged = parse_arm(out, model, context)
    if judged.failure.notna().any():
        raise SystemExit(f"{int(judged.failure.notna().sum())} unreadable responses in {arm}; "
                         "rerun judge for the arm, or inspect raw/ -- they are not filled in")
    _, cands = frame.load(root)
    # Only strings the platform ever graded wrong take a label; the always-accepted ones are
    # correct answers whose category the grade decides, and classify_responses never asks for them.
    responses = cands[cands.role.eq("response") & cands.type.isin(FREE_TEXT) & cands.n_correct.lt(cands.n)]
    labels = responses.merge(judged[["qid", "text", "classification", "uncertainty_marker"]],
                             on=["qid", "text"], how="left")
    covered = labels[labels.classification.notna()]
    print(f"{len(covered)} exact strings labeled from {judged.qid.nunique()} questions by {arm}")
    print(covered.classification.value_counts().to_string())
    uncovered = len(labels) - len(covered)
    if uncovered:
        raise SystemExit(f"{uncovered} ever-wrong strings carry no label: the arm has not judged them yet, "
                         "and a label set must be complete. Finish the arm first.")
    name = set_name(model, context)
    dest = frame.out_dir(classify.labels_dir(root, LABELER, name))
    source = dest / "judged.parquet"
    covered[["qid", "text", "classification", "uncertainty_marker", "course", "type", "bucket"]].to_parquet(
        source, index=False)
    _, metadata = classify.build(root, LABELER, source, name,
                                 rebuild=f"python scripts/prepare/llm_judge/judge_responses.py export --arm {arm}")
    metadata["arm"] = arm
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=1))
    print(f"label set ready: pass --labels {dest} to any analysis")


def agreement(root: Path, n_boot: int, seed: int):
    """Interrater reliability across arms, plus what adding the accepted answers changed.

    Cohen's kappa for each pair of arms and Fleiss' kappa over all of them, on the requests
    every arm labeled. Percent agreement is reported beside kappa because the categories are
    far from balanced: a rare category can hold kappa down where raw agreement looks high,
    and the two numbers answer different questions. Intervals resample question groups, the
    unit the rest of the project resamples.
    """
    out = root / DIR
    wide, arms = labels_table(out)
    complete = wide.dropna(subset=arms).reset_index(drop=True)
    dest = frame.out_dir(out, "agreement")
    # The categories to report are the ones the arms actually used, in the current rubric's
    # order. Reading them from the rubric alone would silently drop a label that older arms
    # carry, after an edit that renamed or removed a category.
    seen = set(pd.unique(complete[arms].to_numpy().ravel()))
    categories = [c for c in RUBRIC["categories"] if c in seen] + sorted(seen - set(RUBRIC["categories"]))
    groups, ginv = np.unique(complete.qgroup.to_numpy(), return_inverse=True)
    by_group = [np.flatnonzero(ginv == g) for g in range(len(groups))]

    def draws():
        rng = np.random.default_rng(seed)
        for _ in range(n_boot):
            yield np.concatenate([by_group[g] for g in rng.integers(0, len(groups), len(groups))])

    pairs = []
    for a, b in itertools.combinations(arms, 2):
        x, y = complete[a].to_numpy(), complete[b].to_numpy()
        boots = [cohen_kappa_score(x[i], y[i]) for i in draws() if len(set(x[i]) | set(y[i])) > 1]
        pairs.append({"arm_a": a, "arm_b": b, "n": len(complete),
                      "percent_agreement": round(float((x == y).mean()), 4),
                      "kappa": round(float(cohen_kappa_score(x, y)), 4),
                      "kappa_low": round(float(np.percentile(boots, 2.5)), 4) if boots else float("nan"),
                      "kappa_high": round(float(np.percentile(boots, 97.5)), 4) if boots else float("nan"),
                      "same_model": a.split(":")[0] == b.split(":")[0],
                      "same_context": a.split(":")[1] == b.split(":")[1]})
    pairwise = pd.DataFrame(pairs)
    pairwise.to_csv(dest / "pairwise_kappa.csv", index=False)

    def fleiss(frame_: pd.DataFrame, columns: list[str]) -> float:
        """Fleiss' kappa: raters are exchangeable here, so only the category counts matter."""
        counts = np.stack([(frame_[columns].to_numpy() == c).sum(1) for c in categories], axis=1).astype(float)
        n = counts.sum(1)
        p_i = (np.square(counts).sum(1) - n) / (n * (n - 1))
        p_bar, p_e = p_i.mean(), np.square(counts.sum(0) / counts.sum()).sum()
        return float((p_bar - p_e) / (1 - p_e))

    overall = [{"set": "all arms", "raters": len(arms), "n": len(complete),
                "fleiss_kappa": round(fleiss(complete, arms), 4),
                "unanimous": round(float(complete[arms].nunique(axis=1).eq(1).mean()), 4)}]
    for context in CONTEXTS:
        columns = [a for a in arms if a.endswith(f":{context}")]
        if len(columns) > 2:
            overall.append({"set": f"{context} only", "raters": len(columns), "n": len(complete),
                            "fleiss_kappa": round(fleiss(complete, columns), 4),
                            "unanimous": round(float(complete[columns].nunique(axis=1).eq(1).mean()), 4)})
    pd.DataFrame(overall).to_csv(dest / "fleiss_kappa.csv", index=False)

    shares = pd.DataFrame({a: complete[a].value_counts(normalize=True) for a in arms}).reindex(categories).fillna(0).round(4)
    shares.to_csv(dest / "category_shares.csv")
    # Which categories reproduce, and the items that decide it. A pooled kappa hides this:
    # one boundary can carry nearly all the disagreement while the rest of the rubric is
    # settled, and it matters which boundary, because each category feeds a different part
    # of the paper. Every split item is written out, not sampled, so the audit the design
    # doc asks for reads the whole contested set rather than a glance at it.
    per_category = pd.DataFrame([
        {"category": c, "claimed_by_any": int((complete[arms] == c).any(axis=1).sum()),
         "claimed_by_all": int((complete[arms] == c).all(axis=1).sum())} for c in categories])
    per_category["unanimous_share"] = (per_category.claimed_by_all
                                       / per_category.claimed_by_any.clip(lower=1)).round(4)
    per_category.to_csv(dest / "category_stability.csv", index=False)
    split = complete[complete[arms].nunique(axis=1) > 1]
    split[["request_id", "qid", "qgroup", "course", "format", "text", "bucket", *arms]].to_csv(
        dest / "disagreements.csv", index=False)
    # The blind/keyed comparison the design is for: the same model on the same string.
    moves = []
    for model in MODELS:
        blind, keyed = arm_name(model, "blind"), arm_name(model, "keyed")
        if blind in arms and keyed in arms:
            table = pd.crosstab(complete[blind], complete[keyed]).reindex(index=categories, columns=categories, fill_value=0)
            table.to_csv(dest / f"blind_to_keyed.{model}.csv")
            moves.append({"model": model, "changed": round(float(complete[blind].ne(complete[keyed]).mean()), 4),
                          "blind_substantive": round(float(complete[blind].eq("substantive_attempt").mean()), 4),
                          "keyed_substantive": round(float(complete[keyed].eq("substantive_attempt").mean()), 4)})
    context_effect = pd.DataFrame(moves)
    context_effect.to_csv(dest / "context_effect.csv", index=False)

    failures = {a: int(wide[a].isna().sum()) for a in arms}
    report = ["# Response-form judges: agreement\n",
              f"{len(complete)} of {len(wide)} requests carry a label from all {len(arms)} arms. "
              f"Unreadable or missing per arm: {failures}.\n",
              "## Category shares\n", shares.to_markdown(), "",
              "## Does each category reproduce?\n", per_category.to_markdown(index=False),
              f"\n{len(split)} of {len(complete)} items ({100 * len(split) / max(len(complete), 1):.1f}%) "
              "drew more than one label; all of them are in disagreements.csv.\n",
              "## Fleiss' kappa\n", pd.DataFrame(overall).to_markdown(index=False), "",
              "## Pairwise agreement\n", pairwise.to_markdown(index=False), "",
              "## Accepted answers shown or withheld\n", context_effect.to_markdown(index=False), "",
              "Kappa is computed over the requests every arm labeled, so it describes this "
              "complete-case set. Agreement between two language models is reproducibility of "
              "the instrument, not accuracy: no human labels enter here.\n"]
    (dest / "report.md").write_text("\n".join(report))
    print("\n".join(report[:2]))
    print(f"-> {dest}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("prepare", "judge", "submit", "collect", "status", "export", "agreement"):
        s = sub.add_parser(name)
        s.add_argument("root", type=Path, nargs="?", default=frame.RESULTS)
        s.add_argument("--rubric", type=Path, default=RUBRIC_PATH,
                       help="the prompt file to send; an arm refuses calls under a different one")
        if name in ("judge", "submit"):
            s.add_argument("--arm", required=True, help="model:context, e.g. gemini-3.8-flash:blind")
            s.add_argument("--limit", type=int, default=10**9, help="send at most N pending requests")
        if name == "collect":
            s.add_argument("--wait", action="store_true", help="poll until every job is finished")
        if name == "prepare":
            s.add_argument("--seed", type=int, default=0, help="the order requests are frozen in")
            s.add_argument("--force", action="store_true", help="rebuild the frozen request set")
        if name == "judge":
            s.add_argument("--concurrency", type=int, default=16)
            s.add_argument("--temperature", type=float, default=0.0)
        if name == "export":
            s.add_argument("--arm", required=True, help="model:context; becomes response-labels-gemini/<arm>/")
        if name == "agreement":
            s.add_argument("--n-boot", type=int, default=1000)
            s.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.rubric != RUBRIC_PATH:
        globals()["RUBRIC"] = load_rubric(a.rubric)
    if a.command == "prepare":
        prepare(a.root, a.seed, a.force)
    elif a.command == "status":
        table = status(a.root)
        if table.empty:
            raise SystemExit(f"no arms started under {a.root / DIR / 'raw'}")
        print(table.to_string(index=False))
        print(f"\nspent ${table.spent.sum():.2f}; finishing every started arm would add "
              f"${table.rest_of_arm.sum():.2f}")
    elif a.command in ("judge", "submit"):
        model, _, context = a.arm.partition(":")
        if model not in MODELS or context not in CONTEXTS:
            raise SystemExit(f"--arm must be one of {[arm_name(m, c) for m in MODELS for c in CONTEXTS]}")
        if a.command == "judge":
            asyncio.run(run_arm(a.root / DIR, model, context, a.limit, a.concurrency, a.temperature))
        else:
            submit(a.root / DIR, model, context, a.limit)
    elif a.command == "collect":
        collect(a.root / DIR, a.wait)
    elif a.command == "export":
        export(a.root, a.arm)
    else:
        agreement(a.root, a.n_boot, a.seed)


if __name__ == "__main__":
    main()
