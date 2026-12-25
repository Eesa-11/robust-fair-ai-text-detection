# Robust and Fair AI-Generated Text Detection

[![tests](https://github.com/Eesa-11/robust-fair-ai-text-detection/actions/workflows/tests.yml/badge.svg)](https://github.com/Eesa-11/robust-fair-ai-text-detection/actions/workflows/tests.yml)

Do AI-text detectors still work on text from a generator they never saw, and do they
unfairly flag essays by non-native (L2) English writers? This project compares classical
and transformer detectors on both questions and tests a fix: a RoBERTa detector with
stylometric features, L2 training essays and **Group DRO** (Sagawa et al., 2020).

| | Question | Experiment |
|---|---|---|
| E1 | How well does each detector work in-distribution? | F1, AUROC, TPR at 1% FPR |
| E2 (RQ1) | How much does it lose on an unseen generator family? | leave-one-family-out over 7 families |
| E3 (RQ2) | Does it flag L2 essays more often than native ones? | FPR gap with 95% bootstrap CI, by proficiency |
| E4 | Which ingredient helps? | ablation: + style, + L2 data, + Group DRO |

The proposal is in `Project Proposal Robust and Fair AI-Generated Text Detection.pdf`
and the slides in `Presentation.pptx`.

## Results (profile `gpu8`, 3 seeds)

All thresholds flag 1% of **native validation** essays, as a vendor checking only on
native writers would set them. Percentages, mean over seeds.

| Method | AUROC | TPR @ 1% FPR | FPR native | FPR L2 | L2 − native gap [95% CI] | Unseen-family TPR |
|---|---|---|---|---|---|---|
| GPT-2 perplexity (zero-shot) | 91.8 | 69.8 | 0.8 | 1.6 | +0.8 [−0.1, 1.8] | 70.3 |
| Stylometric LR | 99.5 | 96.7 | 1.0 | 0.0 | −1.0 [−1.7, −0.5] | 89.2 |
| TF-IDF + LR | 99.9 | 99.2 | 1.1 | **11.2** | **+10.1 [8.2, 12.0]** | 91.1 |
| RoBERTa | 99.9 | 99.2 | 1.6 | 0.3 | −1.2 [−2.0, −0.5] | 98.5 |
| RoBERTa + style | 99.9 | 99.4 | 1.3 | 0.5 | −0.8 [−1.6, −0.1] | – |
| RoBERTa + style + L2 data | 99.9 | 99.2 | 1.3 | 0.0 | −1.3 [−2.0, −0.7] | 98.3 |
| Proposed (+ Group DRO) | 99.6 | 90.8 | 1.5 | 0.1 | −1.4 [−2.1, −0.8] | 98.4 |

Main findings:

- **Bias is detector-specific.** TF-IDF flags 11% of L2 essays at a 1% native FPR. On
  prompts that both groups answered the gap disappears (+0.1 pp), so it largely learned
  *topic*, not L2 style. The RoBERTa variants flag fewer L2 essays than native ones.
- **Generalisation.** Classical models lose 7–8 pp TPR on an unseen family; RoBERTa
  loses under 1 pp.
- **Group DRO** keeps the L2 FPR near zero but costs TPR at a strict 1% FPR in-distribution.

Full tables: `results/gpu8/` · figures: `results/gpu8/figures/`.

## Run it (Windows)

1. Install 64-bit **Python 3.11** (3.12 / 3.13 also work) and tick "Add python.exe to PATH".
2. `git clone` this repository (or download the ZIP) and open the folder.
3. Double-click **`1_SETUP.bat`** once. It needs internet and about 10 GB of disk space.
   It creates `.venv`, installs PyTorch (GPU build if an NVIDIA GPU is found) and
   `requirements.txt`, then runs every step on a tiny sample (`run_all.py --check`).
4. Double-click **`2_RUN.bat`** to run the full experiments. You can close it at any
   time: running it again continues from the last finished step or training run.
5. Double-click **`3_DEMO.bat`** for a local web demo (http://127.0.0.1:7860): paste a
   text to score it, or open test essays together with the saved RoBERTa / Proposed scores.

The processed `gpu8` dataset, its features and all saved predictions are in the repo, so
the demo and `src/evaluate.py` work without training. The RoBERTa activation cache
(~6 GB) is not included; step 4 rebuilds it if you retrain.

`2_RUN.bat` picks the settings for the machine:

| Profile | Hardware | RoBERTa layers trained | Tokens |
|---|---|---|---|
| `gpu8` | NVIDIA GPU, about 8 GB or more | all 12 (as in the proposal) | 512 |
| `gpu4` | NVIDIA GPU, about 4 GB or more | all 12 | 256 |
| `cpu` | no NVIDIA GPU (many hours) | top 2 | 256 |

To choose one yourself: `2_RUN.bat --profile gpu4` (use this if you see "out of memory").
Always say in a report which profile produced the numbers. `results/smoke/` (made by
`--check`) is only a code test: never report those numbers.

Tests: `.venv\Scripts\python.exe -m pytest tests -q`

## Pipeline

| Step | File | Output |
|---|---|---|
| 1 Build a clean, leak-free, length-matched dataset | `src/data.py` | `data/<profile>/processed/dataset.csv` |
| 2 GPT-2 perplexity, burstiness, lexical features | `src/features.py` | `.../features.csv` |
| 3 TF-IDF, stylometric and perplexity baselines | `src/experiments.py classic` | `results/<profile>/preds/` |
| 4 Cache the frozen RoBERTa layers | `src/transformer.py` | `data/<profile>/cache/` |
| 5 Train the RoBERTa variants (resumable) | `src/experiments.py transformer` | `results/<profile>/preds/` |
| 6 Metrics, tables, figures | `src/evaluate.py` | `results/<profile>/*.csv`, `figures/` |

`run_all.py` runs the steps in order; all settings are in `src/config.py` and can be
overridden with `DET_<NAME>` environment variables.

Outputs in `results/<profile>/`: `e1_e3_per_seed.csv` (E1, E3, E4), `e2_per_run.csv` (E2),
`e3_bias.csv` (L2 gap with confidence intervals), `e3_proficiency.csv`,
`flagged_human_essays.csv` (error analysis), `data_log.json` (every filtering step) and `figures/`.

## Data

- DAIGT V2: kaggle.com/datasets/thedrcat/daigt-v2-train-dataset (author's own texts MIT;
  the other sources keep their own licenses)
- ELLIPSE (Feedback Prize ELL corpus): github.com/scrosseye/ELLIPSE-Corpus, CC BY 4.0,
  Crossley et al. (2023)

770 ELLIPSE essays are also in DAIGT V2 as ordinary human text; `src/data.py` removes them.
DAIGT V2 does not record native status, so "native" means "not known to be L2".
Generators are grouped into 7 families (GPT, Llama-2, Mistral, Claude, Falcon, PaLM,
Cohere) so that holding one out removes all of its versions.
