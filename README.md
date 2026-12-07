# What Can Errors Tell Us?

Code for the paper **"What Can Errors Tell Us? Evaluating Error-Affinity Measures in
Free-Text Learning Data"** by Yumou Wei, John Stamper and Paulo F. Carvalho.

A binary grade treats "transcription" for *translation* the same as "I don't
know." The paper defines *response affinity* as how well a free-text response matches
what the question asks for, and evaluates six automated measures of it on 124,383
fill-in-the-blank and short-answer responses from a classroom study of spaced practice.
This repository holds the full pipeline: preparing the data, labeling the response
categories, scoring every response with the six measures, and the three analyses.

| Measure | Type | Script |
|---|---|---|
| Edit similarity | String matching | `scripts/score/baselines.py` |
| SBERT cosine | String matching | `scripts/score/baselines.py` |
| Gemini cosine | Contextual similarity | `scripts/score/score_gemini_embed.py` |
| Phi-4 PMI | Contextual similarity | `scripts/score/score_lm.py`, `score_local.py` |
| Phi-4 closeness | Closeness judgment | `scripts/score/score_lm.py`, `score_local.py` |
| Jev closeness | Closeness judgment | `scripts/score/score_jev.py` |

## Layout

```
scripts/
  prepare/        the dataset, the candidate frame, and the response-category labels
    llm_judge/    the Gemini judge that labels incorrect responses, and its rubrics
  score/          one scorer per file
  eval/
    shared/       the transaction loader and the within-question z-score
    part1/        RQ-1: what each measure captures
    part2/        RQ-2: how error affinity changes with practice
    part3/        RQ-3: how well error affinity predicts later performance
  paper/          the paper's figures, drawn from saved results
tests/            synthetic checks; no data needed
```

Each script's docstring describes what it computes and what it writes.

## Setup

The project uses [uv](https://docs.astral.sh/uv/) and Python 3.12 or later.

```bash
uv sync                    # the analyses, the figures, edit similarity and SBERT
uv sync --extra judge      # adds the Gemini client (response labels, Gemini cosine)
uv sync --extra serve      # adds what a local Phi-4 endpoint needs
uv sync --extra local      # or: Phi-4 scored in process, without an endpoint
```

Two dependencies are installed from GitHub release tags:
[LeapFit](https://github.com/weiyumou/LeapFit) fits the regression models and
[KCluster](https://github.com/weiyumou/KCluster) runs the local language model.

The scorers that call a hosted model read their key from the environment or from a
`.env` file in the working directory: `GEMINI_API_KEY` for the Gemini judge and
embedding, and `TYPESAFE_API_KEY` for Jev. Phi-4 needs a local copy of
[Phi-4-mini-instruct](https://huggingface.co/microsoft/Phi-4-mini-instruct).

## Data

Data available upon request.

The scripts expect the study's transaction export in `data/` and write everything they
compute to `results/`. Neither directory is part of this repository:

```
data/
  spacing-exp2/
    original/transactions.txt    the transaction export (tab-separated, DataShop style)
    prepared/                    written by prepare_inputs.py
results/                         the results root every script reads and writes
  input/                         the candidate frame, the folds, and the label sets
  scores/                        one directory per scorer
  part1/  part2/  part3/         the analyses
```

`results` is the default results root. Every script takes another root as its one
positional argument.

## Reproducing the paper

Run the commands from the repository root, in this order. Prefix each with `uv run`, or
activate the environment first.

### 1. Prepare the inputs

```bash
python scripts/prepare/prepare_inputs.py data/spacing-exp2/original/transactions.txt data/spacing-exp2/prepared
python scripts/prepare/build_frames.py
```

`build_frames.py` writes the candidate frame: one row per accepted answer, distractor, and
distinct student response. Every scorer reads this frame, so all six measures score the
same strings.

The paper's response categories come from Gemini. The judge sees the question and the
response, but not the accepted answers:

```bash
RUBRIC=scripts/prepare/llm_judge/prompts/response_form_rubric.teacher.toml
JUDGE=scripts/prepare/llm_judge/judge_responses.py

python $JUDGE prepare --rubric $RUBRIC
python $JUDGE judge   --rubric $RUBRIC --arm gemini-3.8-flash:blind
python $JUDGE export  --rubric $RUBRIC --arm gemini-3.8-flash:blind
```

This writes the label set `results/input/response-labels-gemini/flash-3_8-blind/`, which
every script that takes `--labels` reads by default.
`python scripts/prepare/classify_responses.py` builds an optional regex label set instead,
a transparent lexical baseline the paper does not use.
The two agreement checks in the paper are the arms `gemini-3.8-flash:keyed` and
`gemini-2.5-pro:blind`, compared with `python $JUDGE agreement --rubric $RUBRIC`.
`prepare` prints what each arm will cost before anything is sent.

### 2. Score the responses

```bash
python scripts/score/baselines.py                       # Edit similarity, SBERT cosine
python scripts/score/score_gemini_embed.py              # Gemini cosine
python scripts/score/score_jev.py                       # Jev closeness
```

Phi-4 is scored against a local endpoint, which KCluster serves (`--extra serve`):

```bash
kcluster serve --llm_path <Phi-4-mini-instruct directory> --port 8080

python scripts/score/score_lm.py pmi   --model phi-4          # Phi-4 PMI
python scripts/score/score_lm.py close --model phi-4          # Phi-4 closeness
python scripts/score/score_lm.py close --model phi-4 --swap   # the key-swap test of RQ-1
```

`score_local.py` runs the same `pmi` and `close` measures in process, given
`--llm-path <model directory>`. Each scorer caches what it has sent or scored, so an
interrupted run resumes where it stopped.

### 3. Run the analyses

```bash
LABELS=results/input/response-labels-gemini/flash-3_8-blind

# RQ-1: category distributions, within-question AUC, key swap, split-half reliability
python scripts/eval/part1/validity.py --labels $LABELS
python scripts/eval/part1/key_swap.py --labels $LABELS
python scripts/eval/part1/profiles.py --labels $LABELS

# RQ-2: drift and fatigue, then the practice curves
python scripts/eval/part2/setup.py           --labels $LABELS
python scripts/eval/part2/practice_curves.py --labels $LABELS --name flash-3_8-blind-v3

# RQ-3: the next practice response, the two posttests, and the shuffled-score check
python scripts/eval/part3/prediction.py --labels $LABELS --name flash-3_8-blind-session8-v2 --n-jobs 6
python scripts/eval/part3/retention.py  --labels $LABELS --name retention-flash-3_8-blind-v2 --n-jobs 5
python scripts/eval/part3/permutation_null.py results/part3/flash-3_8-blind-session8-v2
```

Each analysis writes a `report.md` and the CSV files behind it. A named run is not
overwritten; choose another `--name` for another configuration.

The robustness checks of RQ-3 rerun the practice forecast under another split of the
data, or with the last error taken from the same question group:

```bash
PREDICT=scripts/eval/part3/prediction.py

python $PREDICT --labels $LABELS --name flash-3_8-blind-session6  --origin 6  --n-jobs 6   # train on sessions 1-6
python $PREDICT --labels $LABELS --name flash-3_8-blind-session10 --origin 10 --n-jobs 6   # train on sessions 1-10
python $PREDICT --labels $LABELS --name flash-3_8-blind-calendar  --split calendar --n-jobs 6       # one date splits all students
python $PREDICT --labels $LABELS --name flash-3_8-blind-qgroup    --quality-kc qgroup --n-jobs 6    # last error on the same question group
python $PREDICT --labels $LABELS --name flash-3_8-blind-by-course --split course --n-jobs 6         # each course held out in turn
```

The course split fits the models on twelve courses and scores the thirteenth, for every
course in turn. It runs without student intercepts, since every student of a held-out
course is unseen.

### 4. Draw the figures

```bash
python scripts/paper/figures_part1.py --labels $LABELS   # categories, auc, reliability
python scripts/paper/figures_part2.py                    # curves, effects
python scripts/paper/figures_part3.py                    # prediction, coefficients
```

The figures are written to `figures/part1`, `figures/part2` and `figures/part3`. They are
drawn from the saved CSV files and recompute no statistic.

## Tests

```bash
uv run pytest
```

The tests use small synthetic tables and need neither the data nor a model.

## Citation

```bibtex
@inproceedings{wei2027errors,
  title     = {What Can Errors Tell Us? {E}valuating Error-Affinity Measures in Free-Text Learning Data},
  author    = {Wei, Yumou and Stamper, John and Carvalho, Paulo F.},
  booktitle = {Proceedings of the 17th International Learning Analytics and Knowledge Conference (LAK 2027)},
  year      = {2027}
}
```

## License

MIT. See [LICENSE](LICENSE).
