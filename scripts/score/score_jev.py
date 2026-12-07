"""Score every candidate answer string with Jev closeness (TypeSafe).

Reads the shared frame through ``frame.load``, which builds it from the dataset if it is
not there, and writes everything into ``<root>/scores/jev/``. For each Multiple Choice, Fill in
Blank and Short Answer item the candidates are its accepted answers (role ``reference``),
its authored or borrowed distractors (``distractor``) and every distinct non-blank student
string (``response``). A string is one candidate: stripped, inner whitespace collapsed,
otherwise as typed, so "Uterus" and "uterus" are two rows.

One request per candidate string and accepted answer. The state is {question, correct_answer,
student_answer}, laid out like Phi-4's prompt lines, and two Nouls ask Phi-4's questions of the
state fields: "Is `student_answer` correct?" and "Is `student_answer` close to
`correct_answer`?". The second is Jev closeness. Over several accepted answers the probabilities
are combined as Phi-4 combines its log-odds, by log-mean-exp on the logit scale (clipped at
0.005, since Jev rounds to two decimals); the per-pair values are kept in framed_pairs.parquet.

The model is pinned with --model. Every raw response is appended to raw_framed.jsonl with a hash
of the model, state, questions and candidate ids, so an interrupted run resumes where it
stopped, and a rebuilt candidate table, a new model or a new prompt is re-sent instead of
reused. --dry-run prints requests and the request count, and sends nothing.

Usage:
    python scripts/score/score_jev.py [results] [--model jev-1.13.0] [--dry-run QIDS|all]
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "prepare"))   # scripts/prepare/: the frame
import build_frames as frame
import numpy as np
import pandas as pd

# Phi-4's two questions over a state laid out like Phi-4's prompt lines, with the state fields
# referenced in backticks as Jev's requests do.
FRAMED = {"correct": "Is `student_answer` correct?",
          "close": "Is `student_answer` close to `correct_answer`?"}
CLIP = 0.005   # half of Jev's two-decimal rounding step: 0.00 and 1.00 become finite log-odds


def request_hash(state: dict, questions: dict, model: str, ids: list) -> str:
    """A hash of exactly what is sent and of the rows it will be written back to, so a cache
    entry is reused only for an identical request against an identical candidate table."""
    body = {"model": model, "state": state, "ids": [int(i) for i in ids],
            "questions": {k: q.model_dump() for k, q in questions.items()}}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]


def make_jobs(questions: list[dict], cands: pd.DataFrame, model: str) -> list[dict]:
    """One job per (string, accepted answer): the pair is the state, so nothing fans out. A string
    that is both an accepted answer and a student response under one question is sent once and
    written to both rows."""
    from typesafe_sdk import Noul
    qs = {kind: Noul(instructions=text) for kind, text in FRAMED.items()}
    jobs = []
    for q in questions:
        rows = cands[cands.qid == q["qid"]]
        for text, ids in rows.groupby("text", sort=False).groups.items():
            for r, ref in enumerate(q["references"]):
                state = {"question": q["stem"], "correct_answer": ref, "student_answer": text}
                jobs.append({"qid": q["qid"], "chunk": f"{ids[0]}:{r}", "ids": [int(i) for i in ids], "ref": r,
                             "state": state, "questions": qs, "sha": request_hash(state, qs, model, ids)})
    return jobs


def read_cache(cache: Path, want: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The per-pair table and, per candidate, the log-mean-exp of the pairs' log-odds mapped back
    to a probability; a candidate with one accepted answer keeps its value untouched."""
    records = {}
    with open(cache) as f:
        for line in f:
            d = json.loads(line)
            if (d["qid"], d["chunk"]) in want:
                records[d["qid"], d["chunk"]] = d
    if stale := [k for k, d in records.items() if d.get("sha") != want[k]]:
        raise RuntimeError(f"{cache.name}: {len(stale)} cached pairs were scored for a different request")
    pairs = pd.DataFrame([dict(cid=cid, ref=int(d["chunk"].split(":")[1]), model=d["model"],
                               **{k: d["answers"][k]["noul"] for k in FRAMED})
                          for d in records.values() for cid in d["ids"]])
    per = pairs.groupby("cid")
    out = pd.DataFrame({"framed_model": per.model.first(), "framed_refs": per.size()})
    for k in FRAMED:
        lme = per[k].apply(lambda p: float(np.log(np.mean(p.clip(CLIP, 1 - CLIP) / (1 - p.clip(CLIP, 1 - CLIP))))))
        out[f"framed_{k}"] = np.where(out.framed_refs == 1, per[k].first(), 1 / (1 + np.exp(-lme)))
    return pairs, out


async def run_jobs(jobs: list[dict], cache: Path, concurrency: int, model: str):
    """Send every job whose request hash is not already in the cache; append each raw response
    as it lands, superseding any earlier record for the same pair."""
    from typesafe_sdk import AsyncTypeSafeClient, RetryPolicy
    done = {}
    if cache.exists():
        with open(cache) as fh:
            for line in fh:
                d = json.loads(line)
                done[d["qid"], d["chunk"]] = d.get("sha")  # a later record supersedes an earlier one
    todo = [j for j in jobs if done.get((j["qid"], j["chunk"])) != j["sha"]]
    print(f"{cache.name}: {len(done)} cached, {len(todo)} to send")
    sem = asyncio.Semaphore(concurrency)
    t0, n, tokens = time.time(), 0, 0

    async def one(client, job):
        async with sem:
            resp = await client.system_one(job["state"], job["questions"], model=model)
        return job, resp.model_dump()

    async with AsyncTypeSafeClient(retry=RetryPolicy(max_retries=6, backoff_max=15.0, timeout=90.0)) as client:
        with open(cache, "a") as f:
            for coro in asyncio.as_completed([one(client, j) for j in todo]):
                job, d = await coro
                f.write(json.dumps({"qid": job["qid"], "chunk": job["chunk"], "sha": job["sha"], "ids": job["ids"],
                                    "model": d.get("model"), "usage": d.get("usage"), "answers": d["answers"]}) + "\n")
                f.flush()
                n += 1
                tokens += (d.get("usage") or {}).get("input_tokens", 0)
                if n % 50 == 0 or n == len(todo):
                    print(f"  {n}/{len(todo)} requests, {tokens:,} input tokens, {time.time() - t0:.0f}s")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS,
                   help="results root; Jev reads <root>/input/ and writes <root>/scores/jev/")
    p.add_argument("--model", default="jev-1.13.0", help="pinned model id; the full run reported jev-1.13.0")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--dry-run", metavar="QIDS", help="print the requests for these question ids (or 'all' for the "
                                                     "first few) and send nothing")
    args = p.parse_args()

    env_lines = Path(".env").read_text().splitlines() if Path(".env").exists() else []
    for line in env_lines:
        if "=" in line and not line.startswith("#"):
            k, v = line.strip().split("=", 1)
            os.environ.setdefault(k, v.strip().strip('"'))
    qs, cands = frame.load(args.root)
    out = frame.out_dir(args.root, frame.SCORES, "jev")
    jobs = make_jobs(list(qs.values()), cands, args.model)

    if args.dry_run:
        show = jobs[:3]
        if args.dry_run != "all":      # per question: one student response, across every accepted answer
            show = []
            for qid in args.dry_run.split(","):
                mine = [j for j in jobs if j["qid"] == qid and (cands.loc[j["ids"], "role"] == "response").any()
                        and j["state"]["student_answer"] not in qs[qid]["references"]]
                show += [j for j in mine if j["ids"] == mine[0]["ids"]] if mine else []
        print(f"{len(jobs)} requests")
        for j in show:
            print(json.dumps({"model": args.model, "state": j["state"],
                              "questions": {k: q.model_dump() for k, q in j["questions"].items()}},
                             indent=1, ensure_ascii=False))
        return

    cache = out / "raw_framed.jsonl"
    asyncio.run(run_jobs(jobs, cache, args.concurrency, args.model))
    pairs, scored = read_cache(cache, {(j["qid"], j["chunk"]): j["sha"] for j in jobs})
    pairs.join(cands[["qid", "role", "text"]], on="cid").to_parquet(out / "framed_pairs.parquet", index=False)
    if missing := set(cands.index) - set(scored.index):
        raise RuntimeError(f"{cache.name}: {len(missing)} candidates have no score")
    merged = cands.join(scored)
    merged.to_parquet(out / "scores.parquet", index=False)
    print(f"scores: {len(merged)} rows -> {out / 'scores.parquet'}")


if __name__ == "__main__":
    main()
