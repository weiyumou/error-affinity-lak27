"""Contextual Gemini embedding for every candidate in the shared frame: cosine to the key, stem subtracted.

Each candidate is embedded under the question frame ``score_lm.py`` uses for PMI,
``Question: {stem}\\nStudent answer: {text}``. Every accepted answer and
every distractor is embedded in the same slot, and the stem once more with the slot empty.
The two vectors compared therefore differ only in what fills the slot. The stem-only vector
is subtracted from both before the cosine, so the question they share is removed and what
remains is what each string added to it.

Writes ``<root>/scores/<model>/embed.parquet`` under the contract every part reads, one row
per candidate keyed on ``(qid, role, text)``:

    embed         max over accepted answers of cos(v_text - v_stem, v_answer - v_stem)
    embed_raw     the same without the subtraction
    embed_margin  ``embed`` minus the same cosine to the nearest distractor; NaN without one

Vectors are cached beside it, ``prompts.parquet`` and ``vectors.npy`` row for row, so a rerun
embeds only prompts it has not seen, and ``meta.json`` records the model, dimension and task
type they were produced under. Requests go out asynchronously, ``--chunk`` prompts per call
and ``--concurrency`` calls in flight; rate-limit and transport failures are retried with
backoff, anything else stops the run with the cache intact. About 84,000 prompts of some
forty tokens each, so the whole frame costs well under a dollar and takes minutes.

Usage:
    python scripts/score/score_gemini_embed.py [results] [--model gemini-embedding-2] [--limit N]
"""

import argparse
import asyncio
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "prepare"))              # scripts/prepare/: the frame
sys.path.insert(0, str(Path(__file__).parents[1] / "prepare" / "llm_judge"))   # the API key loader
import build_frames as frame
from judge_responses import api_key

FRAME = "Question: {stem}\nStudent answer: {text}"    # score_lm.PMI_FRAMES["q"], context and span joined
TASK = "SEMANTIC_SIMILARITY"                          # one task type for both sides of every cosine
RETRIES, BACKOFF = 6, 2.0


def prompt(stem: str, text: str) -> str:
    """The string sent for one slot filling; an empty text leaves the slot empty for the stem vector."""
    return FRAME.format(stem=stem, text=text).rstrip()


def load_cache(out: Path) -> tuple[list[str], np.ndarray | None]:
    if not (out / "prompts.parquet").exists():
        return [], None
    return pd.read_parquet(out / "prompts.parquet").prompt.tolist(), np.load(out / "vectors.npy")


async def embed(client, model: str, prompts: list[str], chunk: int, concurrency: int, dim: int | None,
                out: Path, cached: tuple[list[str], np.ndarray | None]) -> tuple[list[str], np.ndarray]:
    """Embed the prompts not yet cached, in waves, writing the cache after each wave."""
    from google.genai import types

    config = types.EmbedContentConfig(task_type=TASK, output_dimensionality=dim)
    gate = asyncio.Semaphore(concurrency)
    done_prompts, vectors = cached

    async def one(batch: list[str]) -> np.ndarray:
        async with gate:
            for attempt in range(RETRIES):
                try:
                    # One Content per string: a plain list of strings is one content in parts.
                    contents = [types.Content(parts=[types.Part(text=s)]) for s in batch]
                    rsp = await client.aio.models.embed_content(model=model, contents=contents, config=config)
                    if len(rsp.embeddings) != len(batch):
                        raise RuntimeError(f"{len(batch)} prompts sent, {len(rsp.embeddings)} vectors returned")
                    return np.array([e.values for e in rsp.embeddings], dtype=np.float32)
                except Exception as error:
                    transient = getattr(error, "code", None) in (408, 429, 500, 502, 503, 504)
                    if attempt == RETRIES - 1 or not (transient or isinstance(error, TimeoutError)):
                        raise
                    await asyncio.sleep(BACKOFF * 2 ** attempt * (0.5 + np.random.random()))

    batches = [prompts[i:i + chunk] for i in range(0, len(prompts), chunk)]
    wave = concurrency * 10
    for start in range(0, len(batches), wave):
        got = await asyncio.gather(*(one(b) for b in batches[start:start + wave]))
        new = np.concatenate(got)
        vectors = new if vectors is None else np.concatenate([vectors, new])
        done_prompts = done_prompts + [p for b in batches[start:start + wave] for p in b]
        pd.DataFrame({"prompt": done_prompts}).to_parquet(out / "prompts.parquet", index=False)
        np.save(out / "vectors.npy", vectors)
        print(f"  {len(done_prompts)} prompts cached", flush=True)
    return done_prompts, vectors


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS)
    p.add_argument("--model", default="gemini-embedding-2")
    p.add_argument("--dim", type=int, default=None, help="output dimensionality; default is the model's")
    p.add_argument("--chunk", type=int, default=100, help="prompts per request")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--limit", type=int, default=None, help="embed at most this many new prompts, for a trial")
    args = p.parse_args()
    from google import genai

    qs, cands = frame.load(args.root)
    out = frame.out_dir(args.root, frame.SCORES, args.model)
    stems = {q: qs[q]["stem"] for q in qs}
    wanted = {prompt(stems[q], t) for q, t in zip(cands.qid, cands.text)}
    wanted |= {prompt(stems[q], "") for q in stems}
    for q in qs.values():                                     # the key and distractors may not all be candidates
        wanted |= {prompt(q["stem"], a) for a in q["references"] + q["distractors"]}

    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if meta and (meta["model"], meta["task_type"], meta["dim_requested"]) != (args.model, TASK, args.dim):
        raise SystemExit(f"{out} holds vectors from {meta}; delete it to embed under other settings")
    cached = load_cache(out)
    todo = sorted(wanted - set(cached[0]))
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(wanted)} distinct prompts, {len(cached[0])} cached, {len(todo)} to embed with {args.model}")
    if todo:
        client = genai.Client(api_key=api_key())
        prompts, vectors = asyncio.run(embed(client, args.model, todo, args.chunk, args.concurrency, args.dim, out, cached))
        meta_path.write_text(json.dumps({"model": args.model, "task_type": TASK, "dim_requested": args.dim,
                                         "dim": int(vectors.shape[1]), "frame": FRAME, "n_prompts": len(prompts)}, indent=1))
    else:
        prompts, vectors = cached
    missing = wanted - set(prompts)
    if missing:
        raise SystemExit(f"{len(missing)} prompts still unembedded; rerun without --limit to finish")

    # Score every candidate: the cosine to the nearest accepted answer, with and without the
    # stem removed, and the margin over the nearest distractor.
    row = {s: i for i, s in enumerate(prompts)}

    def cos(me: int, others: list[str], center: np.ndarray | None) -> float:
        if not others:
            return float("nan")
        a, m = vectors[me], vectors[[row[o] for o in others]]
        if center is not None:
            a, m = a - center, m - center
        return float(((m / np.linalg.norm(m, axis=1, keepdims=True)) @ (a / np.linalg.norm(a))).max())

    embed_, raw, margin = [], [], []
    for q, t in zip(cands.qid, cands.text):
        s, refs, dis = stems[q], qs[q]["references"], qs[q]["distractors"]
        rp, dp, center = [prompt(s, a) for a in refs], [prompt(s, d) for d in dis], vectors[row[prompt(s, "")]]
        me = row[prompt(s, t)]
        embed_.append(cos(me, rp, center))
        raw.append(cos(me, rp, None))
        margin.append(embed_[-1] - cos(me, dp, center))
    scores = cands[["qid", "role", "text"]].assign(embed=embed_, embed_raw=raw, embed_margin=margin)
    scores.to_parquet(out / "embed.parquet", index=False)
    meta = json.loads(meta_path.read_text())
    meta["candidates_sha256"] = hashlib.sha256((args.root / "input/candidates.parquet").read_bytes()).hexdigest()
    meta_path.write_text(json.dumps(meta, indent=1))
    resp = cands.role == "response"
    print(f"{len(cands)} candidates, {meta['dim']}-d {args.model} -> {out / 'embed.parquet'}")
    print(scores[resp].assign(bucket=cands.bucket[resp]).groupby("bucket")[["embed", "embed_raw", "embed_margin"]].mean().round(3))


if __name__ == "__main__":
    main()
