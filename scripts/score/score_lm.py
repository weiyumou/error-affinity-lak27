"""Score the shared candidate frame with a local language model: Phi-4 PMI and Phi-4 closeness.

Every method calls ``frame.load``, which builds ``<root>/input/`` on first use,
and emits one row per candidate keyed on ``(qid, role, text)`` into
``<root>/scores/<model>/``, the same contract ``baselines.py`` satisfies. So every
measure scores the identical strings and differs only in the method, and the
analyses read them side by side without any per-method special casing.

    pmi      Per-token PMI between the question and the response, off two passes
             over one byte-identical span, so the token count cancels:

                 pmi = [ log P(t | Q) - log P(t | -) ] / |t|

             where Q is "Question: {stem}\\nStudent answer:" and - is the bare
             label "Student answer:".

    close    s(t) = lme_i [ log P(True | stem, a_i, t) - log P(False | ...) ]
             The model is asked whether the student's answer is close to the
             correct answer, and judges at a single softmax position. `True` and
             `False` are single tokens, so this carries no length term of its own.
             Several accepted answers are combined by log-mean-exp, which is
             invariant to how many there are. ``--swap`` writes the key-swap test's
             input instead: every response judged against each of its question's
             distractors in the accepted answer's slot.

Strings are scored exactly as the frame stores them: stripped, inner whitespace
collapsed, case kept. Nothing is lowercased -- casing changes the token sequence
the model sees.

Usage:
    python scripts/score/score_lm.py pmi   --model phi-4 [--url ...]
    python scripts/score/score_lm.py close --model phi-4 [--swap]

The results root defaults to ``results/``; pass another as the one positional
argument to score a different frame.
"""

import argparse
import hashlib
import os
import shutil
import sys
import time
from http.client import HTTPException
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parents[1] / "prepare"))   # scripts/prepare/: the frame

import build_frames as frame

# --- PMI frames ---------------------------------------------------------------
# Each returns (context, scored span). The span is byte-identical in both, so
# its token count cancels in the subtraction. The space that joins the label to
# the answer belongs inside the span, where BPE wants it, and the baseline keeps
# the label: with an empty context the span's first token is never scored while
# still counting toward the length.
#
# The baseline stays neutral rather than becoming (question, no answer).
# Against that one, a response identical to the key scores high when the model
# could not guess the answer from the stem and low when it could, which reads
# question difficulty as answer quality.
PMI_FRAMES = {
    "q": lambda stem, t: (f"Question: {stem}\nStudent answer:", f" {t}"),
    "base": lambda stem, t: ("Student answer:", f" {t}"),
}

# --- closeness prompt ---------------------------------------------------------
# (context, positive token, negative token). In the chat template the reply
# starts the assistant turn and takes no leading space; getting that wrong
# silently scores a different token.
CLOSE_PROMPT = (lambda stem, ref, t:
                f"<|user|>Question: {stem}\n"
                f"Correct answer: {ref}\n"
                f"Student answer: {t}\n"
                "Is the student's answer close to the correct answer? Reply True or False."
                "<|end|><|assistant|>", "True", "False")


def request_id(engine: str, rows, readout: str) -> str:
    """A hash of everything that decides the numbers a pass will produce: which
    engine runs it, which readout is taken, and every row's keys, context and
    scored span.

    Banked results are matched on this rather than on the file being there,
    because the file's name says only which measure was being scored. An
    interrupted pass leaves one behind, and a rerun after an edited prompt, a
    rebuilt frame or a different model would otherwise adopt it: the keys still
    line up, so nothing downstream could notice that half the numbers answer a
    different question.
    """
    h = hashlib.sha256(f"{engine}|{readout}".encode())
    for r in rows:
        h.update(repr(r[:6]).encode())
    return h.hexdigest()[:16]


def stamp(path: Path) -> Path:
    """Where a banked result records the request it was produced for.

    Beside the file rather than inside it: these frames are merged, renamed and
    concatenated downstream, and a column that has to survive all of that is a
    column something will eventually collide with.
    """
    return path.with_name(path.name + ".req")


def banked(path: Path, req: str) -> bool:
    """Whether `path` holds the results of exactly this request.

    Fail-closed: no stamp, an unreadable one or one written for anything else
    all mean the results have to be produced again. The stamp is written after
    the results, so a crash between the two reads as not banked.
    """
    try:
        return path.exists() and stamp(path).read_text() == req
    except OSError:
        return False


def discard(path: Path) -> None:
    """Remove a banked result -- a file or a parts directory -- and its stamp."""
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)
    else:
        path.unlink(missing_ok=True)
    stamp(path).unlink(missing_ok=True)


def write_frame(df: pd.DataFrame, path: Path) -> None:
    """Put a result file in place in one step.

    A multi-GPU run executes every reduction below on every rank, so more than
    one process writes each of these files. They write identical content, so
    the only hazard is a reader picking up a half-written file: each writes its
    own temp and renames, and the rename is atomic. The temp is hidden and
    carries no .parquet suffix, so a crash mid-write cannot leave something the
    loader's glob would pick up.
    """
    tmp = path.with_name(f".{path.name}.{os.getpid()}")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def batches(rows, budget: int, max_n: int):
    """Greedy batches bounded by count x longest context, not by count.

    The server pads a batch to its longest member and materializes a
    (N, vocab, seq) logits tensor, so memory grows with the product. Rows arrive
    sorted by length, so short prompts still travel in large batches.
    """
    batch, longest = [], 0
    for r in rows:
        nl = max(longest, r[-1])
        if batch and ((len(batch) + 1) * nl > budget or len(batch) >= max_n):
            yield batch
            batch, longest = [r], r[-1]
        else:
            batch.append(r)
            longest = nl
    if batch:
        yield batch


def call(op, spans, ctxs, tries: int = 6, splits: int = 4):
    """One scoring call, surviving an out-of-memory error and a server restart.

    Out of memory is a size problem, so the batch halves. A dropped connection
    is not: the server is gone for a while and the same batch is worth waiting
    for. A multi-hour sweep outlives at least one restart.
    """
    for attempt in range(tries):
        try:
            return _halve(op, spans, ctxs, splits)
        except (OSError, HTTPException) as e:
            if attempt == tries - 1:
                raise
            wait = 30 * (attempt + 1)
            print(f"  lost the server ({type(e).__name__}); retrying in {wait}s", flush=True)
            time.sleep(wait)


def _halve(op, spans, ctxs, splits):
    try:
        return op(spans, ctxs).tolist()
    except RuntimeError as e:
        if "out of memory" not in str(e).lower() or len(spans) == 1 or splits == 0:
            raise
        h = len(spans) // 2
        return _halve(op, spans[:h], ctxs[:h], splits - 1) + _halve(op, spans[h:], ctxs[h:], splits - 1)


def run(llm, rows, path: Path, checkpoint: int, budget: int, batch: int, label: str, *, req: str):
    """Score every row's log-probability, banking partial results so a crash costs minutes not hours.

    Every row is (qid, role, text, slot, context, span, length estimate) -- one
    shape for every method, so nothing here has to know which it is scoring.
    Parts are concatenated into one file and removed only once it is written.

    ``req`` is the request these results have to belong to. Anything banked for
    a different one is thrown away and scored again rather than adopted: the
    partial rows are keyed on (qid, role, text, slot), which an edited prompt or
    a different model leaves untouched, so nothing further down could tell the
    difference. Only intermediates are discarded this way -- the measures below
    delete them on success anyway -- and never a finished measure.
    """
    pdir = path.with_suffix(".parts")
    if path.exists():
        # A pass that finished in an earlier process. Without this a method with
        # more than one pass loses everything when the server drops between
        # them: the earlier pass is held in memory until the last one lands.
        # The caller removes these once every pass is in.
        if banked(path, req):
            got = pd.read_parquet(path)
            print(f"{label}: {len(got):,} rows already complete", flush=True)
            return got
        print(f"{label}: {path.name} was banked for a different request; scoring it again", flush=True)
        discard(path)
    if pdir.exists() and not banked(pdir, req):
        print(f"{label}: {pdir.name} was banked for a different request; starting over", flush=True)
        discard(pdir)
    done = set()
    if pdir.exists():
        have = [pd.read_parquet(f) for f in sorted(pdir.glob("*.parquet"))]
        if have:
            prev = pd.concat(have, ignore_index=True)
            done = set(map(tuple, prev[["qid", "role", "text", "slot"]].to_numpy()))
            print(f"{label}: resuming, {len(done):,} already banked", flush=True)
            rows = [r for r in rows if (r[0], r[1], r[2], r[3]) not in done]
    rows = sorted(rows, key=lambda r: r[-1])
    print(f"{label}: {len(rows):,} scorings", flush=True)

    out, t0, part = [], time.time(), len(list(pdir.glob("*.parquet"))) if pdir.exists() else 0

    def flush():
        nonlocal out, part
        if out:
            pdir.mkdir(parents=True, exist_ok=True)
            stamp(pdir).write_text(req)
            pd.DataFrame(out).to_parquet(pdir / f"part-{part:05d}.parquet", index=False)
            part, out = part + 1, []

    n = 0
    for b, chunk in enumerate(batches(rows, budget, batch)):
        ctxs = [c[4] for c in chunk]
        spans = [c[5] for c in chunk]
        lp = call(llm.log_prob, spans, ctxs)
        ntok = [len(t) for t in llm.tokenizer(spans)["input_ids"]]
        for c, v, k in zip(chunk, lp, ntok, strict=True):
            out.append({"qid": c[0], "role": c[1], "text": c[2], "slot": c[3], "lp": v, "n_tok": k})
        n += len(chunk)
        if len(out) >= checkpoint:
            flush()
        if b % 100 == 0:
            el = time.time() - t0
            print(f"  {n:,}/{len(rows):,}  {el:.0f}s  eta {el / max(n,1) * (len(rows) - n):.0f}s", flush=True)
    flush()
    got = pd.concat([pd.read_parquet(f) for f in sorted(pdir.glob("*.parquet"))], ignore_index=True)
    got.to_parquet(path, index=False)
    stamp(path).write_text(req)    # after the results, so a crash between the two reads as unbanked
    discard(pdir)
    print(f"{label}: {len(got):,} rows in {time.time()-t0:.0f}s\n", flush=True)
    return got


def http_runner(url: str, checkpoint: int, budget: int, batch: int):
    """One pass, run against a ``kcluster serve`` endpoint.

    The seam between what is scored and what runs it. ``score_local.py`` supplies
    the same callable backed by Lightning, so the prompts, the rows and the
    reductions below are shared and the engine is the only difference.

    Two attributes come with it: ``name``, for the line each measure prints
    about what scored it, and ``say``, which the measures print through. Only
    the engine knows whether this process is one of several, so only the engine
    can say whether this process should be the one talking.
    """
    from kcluster.engine.http import HttpLangModel
    llm = HttpLangModel(url, timeout=3600)
    # What the model is, not where it is answering from: the same checkpoint
    # behind a different port gives comparable numbers, a different checkpoint
    # does not.
    engine = llm.model_id

    def run_pass(rows, path, label, *, choices=None):
        if choices is None:
            return run(llm, rows, path, checkpoint, budget, batch, label,
                       req=request_id(engine, rows, "log_prob"))
        # Two alternatives at one position are one forward pass in the local
        # engine. Over HTTP they are two calls: /log_prob scores a span, and the
        # endpoint that would return the whole distribution sends every one of
        # the model's vocabulary entries per row as JSON. Same numbers, twice
        # the work.
        req = request_id(engine, rows, f"choices:{choices}")
        if path.exists():
            if banked(path, req):
                got = pd.read_parquet(path)
                print(f"{label}: {len(got):,} rows already complete", flush=True)
                return got
            print(f"{label}: {path.name} was banked for a different request; scoring it again", flush=True)
            discard(path)
        out, subs = None, []
        for tok, col in zip(choices, ("lp_pos", "lp_neg"), strict=True):
            subs.append(path.with_name(f"{path.stem}.{col}.parquet"))
            half = [(*r[:5], tok, r[6]) for r in rows]
            got = run(llm, half, subs[-1], checkpoint, budget, batch, f"{label}/{col}",
                      req=request_id(engine, half, "log_prob"))
            got = got.rename(columns={"lp": col}).drop(columns="n_tok")
            out = got if out is None else out.merge(got, on=["qid", "role", "text", "slot"])
        out.to_parquet(path, index=False)
        stamp(path).write_text(req)
        for f in subs:
            discard(f)
        return out

    run_pass.name = f"{llm.model_id} at {url}"
    run_pass.say = print          # one process, so it always talks
    return run_pass


def score_pmi(root: Path, model: str, run_pass):
    """Per-token PMI for every candidate: what the question contributes to the response's likelihood."""
    qs, cands = frame.load(root)
    dest = frame.out_dir(root, frame.SCORES, model)
    say = run_pass.say
    say(f"model: {run_pass.name}   {len(cands):,} candidates")

    idx = pd.MultiIndex.from_frame(cands[["qid", "role", "text"]])
    raw, parts = {}, []
    for name, fn in PMI_FRAMES.items():
        # The baseline does not mention the stem, so one score serves every
        # question that string appears under; the question frame is scored once
        # per candidate.
        stem_free = fn("A", "z")[0] == fn("B", "z")[0]
        if stem_free:
            rows = [(None, None, t, name, *fn("", t)) for t in sorted(set(cands["text"]))]
        else:
            rows = [(r.qid, r.role, r.text, name, *fn(qs[r.qid]["stem"], r.text)) for r in cands.itertuples()]
        rows = [(a, b, c, d, ctx, span, len(ctx) // 3 + len(span) // 3 + 8)
                for a, b, c, d, ctx, span in rows]
        parts.append(dest / f"_pmi_{name}.parquet")
        got = run_pass(rows, parts[-1], name)

        if stem_free:
            by = dict(zip(got["text"], got["lp"] / got["n_tok"]))
            raw[name] = cands["text"].map(by).to_numpy()
        else:
            m = got.set_index(["qid", "role", "text"])
            raw[name] = (m["lp"] / m["n_tok"]).reindex(idx).to_numpy()

    out = cands[["qid", "role", "text"]].assign(pmi=raw["q"] - raw["base"], pmi_frame=raw["q"], pmi_base=raw["base"])
    path = dest / "pmi.parquet"
    write_frame(out, path)
    for f in parts:
        discard(f)
    say(f"wrote {len(out):,} rows to {path}")
    say(out.merge(cands[["qid", "role", "text", "bucket"]], on=["qid", "role", "text"])
           .groupby("bucket")["pmi"].mean().round(3).to_string())


def score_close(root: Path, model: str, run_pass, swap: bool = False):
    """One True/False closeness judgment per candidate and accepted answer, reduced to a score.

    ``swap`` is the key-swap test's input: every response judged against each of
    its question's distractors in the accepted answer's slot, written as
    ``close_swap.parquet``, one row per (response, slot). The measure file is not
    touched, so the accepted-answer scores the paper reports stay the ones scored
    in their own batches.
    """
    qs, cands = frame.load(root)
    dest = frame.out_dir(root, frame.SCORES, model)
    fn, pos_tok, neg_tok = CLOSE_PROMPT
    say = run_pass.say
    say(f"model: {run_pass.name}   {len(cands):,} candidates, closeness{' (key swap)' if swap else ''}")

    if swap:
        rows = [(r.qid, r.role, r.text, f"dis:{j}", ctx, None, len(ctx) // 3 + 8)
                for r in cands[cands.role == "response"].itertuples()
                for j, dis in enumerate(qs[r.qid]["distractors"])
                for ctx in [fn(qs[r.qid]["stem"], dis, r.text)]]
        part = dest / "_close_swap.parquet"
        d = run_pass(rows, part, "close_swap", choices=(pos_tok, neg_tok))
        d["s"] = d["lp_pos"] - d["lp_neg"]
        write_frame(d, dest / "close_swap.parquet")
        discard(part)
        say(f"wrote {len(d):,} swap rows to {dest / 'close_swap.parquet'}")
        return

    rows = []
    for r in cands.itertuples():
        q = qs[r.qid]
        for i, ref in enumerate(q["references"]):
            ctx = fn(q["stem"], ref, r.text)
            rows.append((r.qid, r.role, r.text, f"ref:{i}", ctx, None, len(ctx) // 3 + 8))

    # Both tokens sit at the same position after the same context, so the
    # engine is asked for them together rather than run twice over prompts that
    # differ only in what is read off the end.
    part = dest / "_close.parquet"
    d = run_pass(rows, part, "close", choices=(pos_tok, neg_tok))
    d["s"] = d["lp_pos"] - d["lp_neg"]
    # log-mean-exp over the accepted answers: invariant to how many there are,
    # where plain max drifts upward with the count
    agg = (d.groupby(["qid", "role", "text"])["s"]
            .apply(lambda s: float(np.log(np.exp(s).mean()))).rename("close").reset_index())
    path = dest / "close.parquet"
    write_frame(agg, path)
    discard(part)
    say(f"wrote {len(agg):,} rows to {path}")
    say(agg.merge(cands[["qid", "role", "text", "bucket"]], on=["qid", "role", "text"])
           .groupby("bucket")["close"].mean().round(3).to_string())


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("method", choices=["pmi", "close"])
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS,
                   help="results root; the frame is read from <root>/input/ and built there if absent")
    p.add_argument("--url", default="http://localhost:8080")
    p.add_argument("--model", required=True,
                   help="the model's name; results go to <root>/scores/<model>/ and columns "
                        "take it as a suffix, so phi-4 gives <root>/scores/phi-4/pmi.parquet "
                        "and the column pmi_phi4")
    p.add_argument("--swap", action="store_true",
                   help="close only: judge every response against each distractor instead of "
                        "the accepted answers, for the key-swap test; writes close_swap.parquet only")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--budget", type=int, default=12000, help="count x longest context per call")
    p.add_argument("--checkpoint", type=int, default=25000)
    a = p.parse_args()
    run_pass = http_runner(a.url, a.checkpoint, a.budget, a.batch)
    if a.method == "pmi":
        score_pmi(a.root, a.model, run_pass)
    else:
        score_close(a.root, a.model, run_pass, a.swap)


if __name__ == "__main__":
    main()
