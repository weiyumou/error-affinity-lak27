"""Score the shared frame with KCluster's local engine: the same measures, no server.

``score_lm.py`` talks to a ``kcluster serve`` endpoint over HTTP. That is
convenient while a server happens to be up and expensive when it is not -- a
sweep that loses its connection spends its retries and then dies. This runs the
model in-process through Lightning instead, so there is no connection to lose
and no other job can take the GPU out from under it.

Everything that decides *what* is scored is imported from ``score_lm.py``: the
prompt frames, the rows built from them, and the reductions that turn
log-probabilities into PMI or a closeness score. Only the execution differs,
which is what keeps the two engines comparable. Pass the same ``--model`` and
this writes the same files with the same columns.

Two differences worth knowing:

- **Checkpointing is per pass, not per 25,000 rows.** Lightning writes its
  predictions when the epoch ends, so a pass that dies leaves nothing and starts
  over; a pass that finishes is written and skipped on a rerun of the same
  request. The prompts, the frame, the model path and the dtype go into a hash
  stored beside the file, so a rerun after any of them changed scores the pass
  again instead of reading back numbers that answer a different question.
  Closeness is one pass -- both reply tokens come off the same forward pass --
  and that pass is the long one, about an hour and a half.
- **Numbers will not match the server bit for bit.** Batch composition and
  padding differ, and the dtype is whatever you pass here against whatever the
  server was launched with. Rankings survive it; a calibrated probability does
  not. Score a measure with one engine or the other, not half with each.

Usage:
    python scripts/score/score_local.py pmi   --model phi-4 --llm-path <hf dir>
    python scripts/score/score_local.py close --model phi-4 --llm-path <hf dir> [--devices -1]

``--devices 1`` (the default) puts one model on one accelerator, so a second
model can run beside it; ``-1`` shards one model over every visible GPU, which
is faster for a single job. Pick the GPU with CUDA_VISIBLE_DEVICES.
``--accelerator`` defaults to ``auto``, which finds CUDA on a GPU host and MPS
on an Apple machine; kcluster's own scripts hardcode ``gpu`` and will not start
without CUDA. Needs the ``local`` extra: ``uv sync --extra local``.
"""

import argparse
import shutil
import sys
from functools import partial
from pathlib import Path

import lightning as L
import numpy as np
import pandas as pd
import torch
from lightning.pytorch.callbacks import TQDMProgressBar
from lightning.pytorch.utilities import rank_zero_only
from torch.utils.data import DataLoader, Dataset
from transformers.utils import logging

sys.path.insert(0, str(Path(__file__).parents[1] / "prepare"))   # scripts/prepare/: the frame
sys.path.insert(0, str(Path(__file__).parent))

import build_frames as frame
from kcluster.engine.local import (
    CustomWriter,
    LargeLangModel,
    LogProbScorer,
    collate_pair,
)
from score_lm import (
    banked,
    discard,
    request_id,
    score_close,
    score_pmi,
    stamp,
)

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


class Pairs(Dataset):
    """The (context, span) halves of each row, in the order the caller built them."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i][4], self.rows[i][5]


def collate_prompt(batch, tokenizer, pad_to_multiple_of=None):
    """The contexts alone. Padding is on the left, so every row's last position
    is its last real token -- the one the closeness reply is read from."""
    return tokenizer(text=[c for c, _ in batch], return_tensors="pt", padding=True,
                     pad_to_multiple_of=pad_to_multiple_of)


class ChoiceScorer(L.LightningModule):
    """Log-probability of each of two alternatives at the position after the context.

    Closeness wants log P(True) and log P(False) for one prompt, and both are
    read off the same softmax, so this returns them from one forward pass where
    ``LogProbScorer`` needs two. ``logits_to_keep=1`` runs the output head on
    the last position instead of all of them, which on a 200,000-entry
    vocabulary is most of the arithmetic saved.
    """

    def __init__(self, llm_path: str, ids: list[int], **model_args):
        super().__init__()
        self.model = LargeLangModel.load_model(llm_path, device_map=self.device, **model_args)
        self.register_buffer("ids", torch.tensor(ids), persistent=False)

    def forward(self, batch):
        logits = self.model(**batch, logits_to_keep=1).logits[:, -1]  # (N, V)
        return torch.log_softmax(logits.float(), dim=-1)[:, self.ids]  # (N, 2)


def gather(shard: Path, n: int) -> np.ndarray:
    """Reassemble the rank-stamped .pt files CustomWriter leaves behind.

    Predict uses an unrepeated sampler, so the ranks partition the rows rather
    than padding to a common length; the saved batch indices say which row each
    prediction belongs to. A row nothing wrote stays NaN and raises here, which
    is the check that a crashed rank cannot pass silently.
    """
    out, rank = None, 0
    while (f := shard / f"batch_indices_{rank}.pt").exists():
        [batch_inds] = torch.load(f, weights_only=True)
        preds = torch.load(shard / f"predictions_{rank}.pt", weights_only=True)
        for inds, p in zip(batch_inds, preds, strict=True):
            p = p.float()
            if out is None:
                out = torch.full((n, *p.shape[1:]), torch.nan)
            out[inds] = p
        rank += 1
    if out is None or torch.isnan(out).any():
        missing = "no shards" if out is None else f"{int(torch.isnan(out).any(-1).sum()) if out.ndim > 1 else int(torch.isnan(out).sum())} rows"
        raise RuntimeError(f"{shard}: shards do not cover all {n} rows ({missing})")
    return out.numpy()


def local_runner(llm_path: str, devices, batch_size: int, dtype: str, workers: int, accelerator: str):
    """One pass, run in-process through Lightning; the callable ``score_lm`` expects."""
    L.seed_everything(42)
    logging.set_verbosity(logging.ERROR)
    tokenizer = LargeLangModel.load_tokenizer(llm_path)
    loaded = {}
    # What the model is and at what precision, which decide the numbers. Not
    # --devices or --accelerator: those change batch composition and padding,
    # which moves scores in the fourth decimal and is already tolerated, so a
    # pass resumed on a different number of GPUs should not be thrown away.
    engine = f"{Path(llm_path).resolve()}|{dtype}"
    # Every rank runs the measure end to end, reductions included, so anything
    # printed from shared code is printed once per GPU. This is what the shared
    # code prints through instead.
    say = rank_zero_only(print)

    def run_pass(rows, path, label, *, choices=None):
        kind = "choice" if choices else "log_prob"
        req = request_id(engine, rows, f"{kind}:{choices}")
        if path.exists():
            if banked(path, req):
                got = pd.read_parquet(path)
                say(f"{label}: {len(got):,} rows already complete", flush=True)
                return got
            say(f"{label}: {path.name} was banked for a different request; scoring it again", flush=True)
            if rank_zero_only.rank == 0:
                discard(path)
        if kind not in loaded:  # one model per invocation; the others are never built
            # No trust_remote_code, unlike KCluster's own commands. Phi-4-mini
            # is a native transformers class, and its folder
            # ships a modeling_phi3.py that imports LossKwargs -- a symbol
            # transformers 5 removed -- so trusting it breaks a load that
            # needs no custom code at all.
            if kind == "choice":
                ids = [tokenizer(c)["input_ids"] for c in choices]
                if any(len(i) != 1 for i in ids):
                    raise SystemExit(f"{label}: this tokenizer splits {list(choices)} into {ids}; "
                                     "a one-position readout needs one token each")
                loaded[kind] = ChoiceScorer(llm_path, [i[0] for i in ids], torch_dtype=DTYPES[dtype])
            else:
                loaded[kind] = LogProbScorer(llm_path, torch_dtype=DTYPES[dtype])
        rows = sorted(rows, key=lambda r: r[-1])  # least padding per batch, as over HTTP
        shard = path.parent / f"{path.stem}.shards"
        # One rank owns the shard directory. Every rank runs this function, so
        # letting them all clear and create it is a race -- the second rank
        # deletes what the first just made. The other ranks need it only when
        # they write their shard at the end of the epoch, long after rank 0 has
        # joined the process group, so no barrier is needed to order this.
        if rank_zero_only.rank == 0:
            shutil.rmtree(shard, ignore_errors=True)
            shard.mkdir(parents=True)
            print(f"{label}: {len(rows):,} scorings", flush=True)

        collate = {"choice": collate_prompt, "log_prob": collate_pair}[kind]
        dl = DataLoader(Pairs(rows), batch_size=batch_size, pin_memory=True, shuffle=False,
                        num_workers=workers,
                        collate_fn=partial(collate, tokenizer=tokenizer, pad_to_multiple_of=8))
        trainer = L.Trainer(accelerator=accelerator, devices=devices, logger=False,
                            callbacks=[CustomWriter(output_dir=str(shard), write_interval="epoch"),
                                       TQDMProgressBar(refresh_rate=100)])
        trainer.predict(loaded[kind], dataloaders=dl, return_predictions=False)
        trainer.strategy.barrier()

        if trainer.is_global_zero:
            preds = gather(shard, len(rows))
            if choices:
                cols = {"lp_pos": preds[:, 0], "lp_neg": preds[:, 1]}
            else:
                cols = {"lp": preds,
                        "n_tok": [len(t) for t in tokenizer([r[5] for r in rows])["input_ids"]]}
            pd.DataFrame({"qid": [r[0] for r in rows], "role": [r[1] for r in rows],
                          "text": [r[2] for r in rows], "slot": [r[3] for r in rows],
                          **cols}).to_parquet(path, index=False)
            stamp(path).write_text(req)   # after the results, so a crash between the two reads as unbanked
            shutil.rmtree(shard, ignore_errors=True)
        trainer.strategy.barrier()
        return pd.read_parquet(path)

    run_pass.name = f"{Path(llm_path).name} in process, {devices} {accelerator} device(s), {dtype}"
    run_pass.say = say
    return run_pass


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("method", choices=["pmi", "close"])
    p.add_argument("root", type=Path, nargs="?", default=frame.RESULTS,
                   help="results root; the frame is read from <root>/input/ and built there if absent")
    p.add_argument("--llm-path", required=True, help="local HuggingFace model directory")
    p.add_argument("--model", required=True,
                   help="the model's name; results go to <root>/scores/<model>/ and columns "
                        "take it as a suffix, so phi-4 gives <root>/scores/phi-4/pmi.parquet "
                        "and the column pmi_phi4")
    p.add_argument("--devices", type=int, default=1, help="accelerators for this job; -1 for all visible")
    p.add_argument("--accelerator", default="auto", help="auto, gpu, mps or cpu")
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--dtype", default="float16", choices=list(DTYPES))
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    run_pass = local_runner(a.llm_path, a.devices, a.batch, a.dtype, a.workers, a.accelerator)
    if a.method == "pmi":
        score_pmi(a.root, a.model, run_pass)
    else:
        score_close(a.root, a.model, run_pass)


if __name__ == "__main__":
    main()
