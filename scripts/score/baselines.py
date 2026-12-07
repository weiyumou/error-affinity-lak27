"""Surface baselines for every candidate in the shared frame: SBERT cosine and edit similarity to the key.

Reads the shared frame (``frame.load``, which builds it if it is not there) and writes
``<root>/scores/baseline/baselines.parquet`` with one row per candidate and two columns: ``sbert``, the
cosine between the candidate and the nearest accepted answer under all-mpnet-base-v2 (the
paper's encoder), and ``edit``, rapidfuzz's normalized similarity to the nearest accepted
answer on the case-folded strings. Both take the max over accepted answers. ``sbert_margin``
and ``edit_margin`` subtract the same similarity to the nearest distractor (the paper's margin
baselines); NaN where the question has no distractors.

Usage:
    python scripts/score/baselines.py [results] [--model all-mpnet-base-v2]
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rapidfuzz import fuzz
from sentence_transformers import SentenceTransformer

sys.path.insert(0, str(Path(__file__).parents[1] / "prepare"))   # scripts/prepare/: the frame
import build_frames as frame


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS,
                   help="results root; the frame is read from <root>/input/ and built there if absent")
    p.add_argument("--model", default="all-mpnet-base-v2")
    args = p.parse_args()
    qs, cands = frame.load(args.root)
    path = frame.out_dir(args.root, frame.SCORES, "baseline") / "baselines.parquet"
    refs = {q["qid"]: q["references"] for q in qs.values()}
    dis = {q["qid"]: q["distractors"] for q in qs.values()}

    texts = sorted(set(cands.text) | {r for rs in refs.values() for r in rs} | {d for ds in dis.values() for d in ds})
    model = SentenceTransformer(args.model)
    emb = model.encode(texts, batch_size=256, normalize_embeddings=True, show_progress_bar=True)
    vec = dict(zip(texts, emb))
    sbert = np.array([max(float(vec[t] @ vec[r]) for r in refs[q]) for q, t in zip(cands.qid, cands.text)])
    edit = np.array([max(fuzz.ratio(t.casefold(), r.casefold()) / 100 for r in refs[q])
                     for q, t in zip(cands.qid, cands.text)])
    nan = float("nan")
    sbert_d = np.array([max((float(vec[t] @ vec[d]) for d in dis[q]), default=nan) for q, t in zip(cands.qid, cands.text)])
    edit_d = np.array([max((fuzz.ratio(t.casefold(), d.casefold()) / 100 for d in dis[q]), default=nan)
                       for q, t in zip(cands.qid, cands.text)])
    cands[["qid", "role", "text"]].assign(sbert=sbert, edit=edit, sbert_margin=sbert - sbert_d,
                                          edit_margin=edit - edit_d).to_parquet(path, index=False)
    resp = cands.role == "response"
    print(f"{len(cands)} candidates, model {args.model} -> {path}")
    print(pd.DataFrame({"sbert": sbert[resp], "edit": edit[resp], "bucket": cands.bucket[resp]}).groupby("bucket").mean().round(3))


if __name__ == "__main__":
    main()
