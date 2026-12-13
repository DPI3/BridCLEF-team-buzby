# Wildlife recognition in five-second soundscapes

Megajánlott jegyért

[Coursework notebook](Milestone_2.ipynb) · [Report (PDF)](Report.pdf) · [Report source](Report.tex) · [Final run results](results/clean_run/)

## Team information
Team name: buzby
- Dénes Péter István - PO6MVA
- Szentpéteri Botond - GTRQBY
- Barbély László - TZEWBC
# BirdCLEF kaggle project
## Overview
Our project for the [BirdCLEF 2026](https://www.kaggle.com/competitions/birdclef-2026) Kaggle competition: recognizing
animal species (234 classes: birds, amphibians, insects, mammals, reptiles) in 5-second windows of field recordings.

Milestone I (Parts 1-2) and Milestone II (Part 3) are combined in
[`Milestone_2.ipynb`](Milestone_2.ipynb):
- **Part 1 (Sections 0-6):** data download, exploration and visualization.
- **Part 2 (Sections 7-12):** training / validation / test inputs and outputs. The inputs are embeddings of 5-second
  windows computed by the frozen, pretrained Google Perch v2 model; the outputs are 0/1 label vectors over the 234 species.
- **Part 3 (Sections 3.1-3.7):** train and evaluate a multi-label attention MIL classifier on the prepared Perch embeddings.
  Each recording is a bag of windows. A shared window classifier and species-specific attention pooling produce bag-level predictions;
  padding is masked. The reference uses unit training weights, binary cross-entropy, Adam, validation-based early stopping and a saved best checkpoint.

Part 2 creates one group-aware train/validation/test split before any model training. Bags from the same recording or with
identical cached Perch embeddings stay together. Location, date and source URL are not grouping keys.
All prepared bags are assigned once; no test-connected buffer is discarded. The target is 70/15/15 bags separately for audio and
soundscapes, with primary and secondary labels used for class balance. Part 3 loads this fixed assignment without resplitting. Label-only group moves repair avoidable missing evaluation species while preserving training coverage and source bag counts.
Recording and exact-feature grouping reduce overlap but do not guarantee independent environments. Validation reports ROC AUC, average precision and precision/recall/F1, including source and species breakdowns.
The reserved test set is not scored in Part 3.

Only the notebook is needed to run the pipeline: it installs missing packages and generates its split files itself.
No supplied split CSV, model weights or `assets` folder is required. The filename is retained so existing repository links keep working.

## Data source
- Competition data: [BirdCLEF 2026 on Kaggle](https://www.kaggle.com/competitions/birdclef-2026), downloaded with the
  Kaggle API (`kagglehub`). Training clips come from public sound archives (e.g. iNaturalist); each clip's archive,
  author, original URL and Creative Commons license are listed in `train.csv` (`collection`, `author`, `url`, `license`).
  Use of the data follows the competition rules.
- Pretrained model: [Google Perch v2](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2/2)
  (Kaggle Models).

# How to run
Both options need internet access, sufficient disk space for the downloaded data and generated embeddings, and a Kaggle API token.
Accept the competition rules on Kaggle with the same account first. Section 0 explains authentication.

## 1. Run in Google Colab
1. Open the notebook version you intend to run. The **Open in Colab** badge targets the merged main branch. For local uncommitted changes, upload the local notebook to Colab instead.
2. Choose a GPU runtime (Runtime → Change runtime type) for the full Perch export in Part 2.
3. Add a Colab secret named `KAGGLE_API_TOKEN` and turn on notebook access, or enter the token in the hidden prompt when asked.
4. Run all cells from top to bottom. The first code cell installs missing packages. The data (~16 GB) is downloaded when not already available.
5. Part 3 uses the data and embeddings prepared earlier in the same notebook; it saves each training run in a separate results folder.


## 2. Run locally
1. Open `Milestone_2.ipynb` in VS Code or Jupyter with a Python 3.12 kernel. For the recorded setup, use Python 3.12.3 and the versions in `requirements-tested.txt`.
2. Run all cells in order. The notebook installs missing packages into that kernel.
3. Enter your Kaggle token in the hidden prompt, or provide `KAGGLE_API_TOKEN` as an environment variable.
   An optional UTF-8 `.env` file containing `KAGGLE_API_TOKEN=your_token_here` is also supported; never commit this file.

If you use the repository's existing [uv](https://docs.astral.sh/uv/) environment, run `uv sync` and select its `.venv` kernel.
This is optional; the notebook bootstrap also installs packages missing from that environment. The existing uv lock is a separate environment and differs from the package versions used for the recorded results; do not treat it as an exact reproduction of that environment.
Data is downloaded into `data/` and reused on subsequent runs when available.

Part 2 needs a GPU for the full dataset. To try it on a laptop, set `ALLOW_CPU = True` (Part 2 settings cell) and
`PILOT_FILES_PER_SOURCE = 20` (Section 8).
Pilot runs are for checking the pipeline; a very small dataset may not contain enough independent groups for the Part 3 split.

## Training outputs
By default, Parts 3–5 use `data/prepared/coursework_balanced_hpo/`, with a separate directory for each configuration and training seed.
It saves the model, class mapping, settings, generated split manifests, training history, predictions and evaluation results.
These are generated outputs, not additional input files needed to run the notebook.

# Repository files
| File | Description |
|---|---|
| `Milestone_2.ipynb` | Full pipeline: data preparation, Perch features, baseline, hyperparameter search and final evaluation (Parts 1–5). |
| `coursework_hpo.py` | Matching reusable functions for scripted execution; not required by the notebook. |
| `requirements-tested.txt` | Optional reference package versions for a dedicated environment. |
| `results/` | The `clean_run` folder holds the final recorded results, settings and split audit. |
| `pyproject.toml`, `uv.lock` | Optional repository environment (install with `uv sync`); the notebook installs missing packages itself. |
| `.gitignore` | Keeps the data, `.env` and virtual environments out of git. |
| `data/` *(not in git)* | Downloaded competition data, metadata caches, and the prepared dataset in `data/prepared/`. |
| `.env` *(not in git)* | Your Kaggle token (`KAGGLE_API_TOKEN=...`). |


## Hyperparameter optimization (Parts 4–5)

The existing checked-in `results/hyperparameter_search/`, `results/final_evaluation/`, and
`results/reproducibility/` were generated with previous
splits and search objectives. They are historical records and do not report the current
recording-and-feature-only split or expanded search.

### Reference and common validation objective

Part 3 trains a one-hidden-layer (128 units, ReLU, dropout 0.2) attention MIL model,
with Adam (learning rate 0.001, clipnorm 1), batch size 8 and binary cross-entropy.
Every bag, rating and positive label receives weight one. Primary and secondary labels
are both positive. The shared frozen Perch encoder still produces 1536 features per
5-second window; only the downstream network is trained.

To accelerate repeated training, float32 embeddings are verified and packed once into
one memory-mapped array per split. Each bag's offsets preserve all windows. Batches group
similar lengths and shuffle both bags within buckets and batch order each epoch. The
batch size is an upper bound; an additional 2048 padded-window limit reduces memory use
for long bags. No recording or window is removed by the loader. A changed split requires
a new cache/output directory; an existing cache is never silently reused with another split.

All configurations are compared by the same validation criterion: the mean of audio
macro AP and soundscape macro AP. The best checkpoint maximizes this criterion; ties
use lower unweighted validation BCE. Validation/test labels and metrics are not weighted
by the training configuration. Macro ROC AUC, pooled macro AP, per-source and per-species
metrics are also reported. AP requires at least one positive, and ROC AUC requires
positive and negative examples. The soundscape subset is small and its estimates
have substantial sampling uncertainty.

### Search space

| Parameter | Initial choices or range |
|---|---|
| Shared MLP hidden layers and width | 1–3 layers; 64, 128, 256, 512 units |
| Activation | ReLU, leaky ReLU, Swish |
| Layer normalization | none, LayerNorm |
| Dropout | 0–0.5 |
| Pooling | masked attention, maximum, equal attention/maximum blend |
| Batch size | 8, 16, 32, 64 (subject to padded-window limit) |
| Learning rate | 0.0001–0.003, log scale |
| Optimizer | Adam, AdamW |
| Weight decay (AdamW) | zero or 0.000001–0.001, log scale |
| Learning rate schedule | constant, cosine decay |
| Soundscape versus audio weight | 1, 4, 8, 16, 32, 48 |
| Secondary positive loss weight | 0.25, 0.5, 1, 1.5, 2 |
| Rating 5 versus rating 0.5 weight ratio | 0.25, 0.5, 1, 2, 4; zero/unknown rating neutral |
| Rare-class positive weighting exponent | 0, 0.25, 0.5 |
| Loss | weighted BCE, asymmetric loss |
| Asymmetric negative focusing and margin | gamma 1, 2, 4; margin 0, 0.02, 0.05 |

Source and rating weights multiply each bag's loss and are normalized to mean one on
training data. The primary weight stays one; the secondary and class weights change only
the positive loss term. The class multiplier uses `(median positive bag count / class count)^power`,
clipped to [0.25, 8], calculated from training labels only. With all weights one and BCE,
the reference uses the ordinary binary cross-entropy. Conditional optimizer/loss parameters
are inactive in configurations that do not use them.

### Resumable search

Part 4 trains twelve additional seeded configurations: four change training weights/loss,
four change the model and optimizer, and four change both. It uses a successive-halving
bracket on the **complete training set**: twelve candidates train to four epochs, four
continue to eight, two continue to sixteen and then receive the full maximum of twenty
epochs. Every trial may stop after four epochs without an improvement, with a minimum of
four epochs. The best validation checkpoint is retained. This is a resource-allocation
search inspired by Hyperband; it is not a complete multi-bracket Hyperband implementation.

The refinement plan tests the numerical neighborhood of the best full-budget candidate.
For discrete values at an endpoint and continuous values in the outer 10% of an interval,
it explicitly creates an outward candidate wherever the documented physical/compute
limits permit it. A saved refinement plan records every changed bound. The baseline and
two best non-baseline full-budget candidates are confirmed with training seeds 42, 43, 44.
Further outward rounds are conditional on the confirmed winner still reaching an expandable
edge (up to six refinement rounds). The highest mean validation objective wins, with the lower
configuration index as tie breaker. The final artifact always uses training seed 42, not the
best individual seed. If a boundary can still expand after the configured rounds,
Section 4.4 prints the parameter, current bound and a possible new bound. The weight
study and test continue with the validation-selected settings, and the notice is
preserved in the selection record. To expand the search manually, change
`INITIAL_SPACE`, `BOUNDARY_RULES` or `MAX_REFINEMENT_ROUNDS` as appropriate in
Section 4.1. Set a fresh `HPO_DIR` in the baseline run cell for the changed search
plan. Choose the limits using validation results.

Run the notebook in order. `HPO_DIR` is generated from Part 2, and Part 4 reuses Part 3's
completed baseline. Set the wall-clock budget in Section 3.1. The default
`TIME_LIMIT_HOURS = 6` applies separately to each invocation of baseline training, the
search, the controlled weight study and the final evaluation. Set it to `None` to disable
the notebook's time limit. Platform limits still apply.

**Live progress**

Sections 4.3 and 4.4 each display a live progress bar in the execution cell output.
It shows the current phase, configuration, seed, and epoch, plus finished and failed
jobs. A job is one configuration/seed/epoch-budget combination, so successive halving
can count a promoted configuration at multiple budgets. Existing checkpoints and saved
results are counted when their jobs enter the plan. The ETA estimates the time left
for currently planned work based on measured epoch durations and pending epoch budgets.
The estimated total can change as early stopping, promotions and new refinements
resolve. The weight study adds any additional challenger seeds after the grid is scored.

**Pause and resume**

1. To request a pause, create an empty `STOP` file inside `HPO_DIR` for the baseline or
   Section 4.3 search. Use `HPO_DIR/controlled_weights/STOP` for Section 4.4 or Part 5.
2. After a time limit or pause, keep the same working directory and its `data/` folder.
   Remove the relevant `STOP` file if you created one.
3. If the notebook kernel is still running, rerun the interrupted execution cell, then
   the remaining cells. If you changed the time limit, rerun Section 3.1 first. If the
   kernel restarted, run the notebook from the top in the same working directory. Use
   persistent storage for `data/` if the notebook runtime may be reset.
4. Training resumes from the latest complete epoch with the saved optimizer state.
   A partially completed epoch repeats. Completed trials, promotion decisions and
   evaluations are reused. The best validation checkpoint is saved separately.
   The batch sequence is seeded by epoch. Random layer streams can differ after a restart.

See `STATUS.json` in the relevant stage directory for progress. A failed optional
candidate is logged and excluded while other trials continue.

Outputs include `plan.json`, `all_configs.json`, `STATUS.json`, `leaderboard.csv`,
`completed_models.csv`, per-epoch histories/checkpoints, per-rung results, `search/`
promotion/refinement plans, `search_results.png`, `seed_comparison.csv` and `selection.json`.
The selection file appears only when the planned search and seed confirmations finish.

### Section 4.4, controlled weight comparison

Keep the selected architecture, optimizer and loss fixed. Cross soundscape weight (1, 4), rating ratio (1, 0.5) and rare-class exponent (0, 0.5). Evaluate all eight settings at seed 42 and reuse matching results when available. If the best row exceeds the search winner at seed 42, confirm both with seeds 42–44 and select by mean balanced validation AP. The controlled comparison checks `controlled_weights/STOP` and saves a separate selection.

### Final evaluation and threshold selection

Part 5 records the chosen model hashes and independently sweeps thresholds 0.01–0.99
on each saved **validation** prediction set. It selects the global threshold maximizing
the mean audio/soundscape micro F1; ties use the threshold closest to 0.5. No new training
is needed for this search. The final table reports both the selected threshold and
fixed 0.5 precision/recall/F1, plus threshold-independent AP and ROC AUC.

`RUN_FINAL_TEST = True` enables the one-time evaluation of the baseline and selected
seed-42 models on train, validation and test after validation-based model selection.
Set it to `False` to review the code without testing. `HPO_DIR/controlled_weights/final_evaluation/` stores checkpoint
hashes, split and label-support audits, probabilities, per-species metrics, threshold curves,
the comparison CSV and figures. Completed evaluations are reused on resume. Test scores
do not select model parameters, weights, thresholds, seeds or split assignments.

### Reproducibility

The notebook contains the full implementation; `coursework_hpo.py` mirrors its function
definitions for local scripted execution. No external split CSV or trained model is required.
The documented full run uses Python 3.12.3, TensorFlow 2.21.0, Keras 3.13.2,
NumPy 2.4.6, pandas 2.2.3 and scikit-learn 1.6.1; the optional `requirements-tested.txt`
documents those package versions. The running experiment writes its exact environment.
The validation of the expanded code includes model/loss/mask and epoch-resume checks.

Until this development branch is merged, the Colab badge opens the existing `main` version.
To review the new notebook before merging, open its `hyperparameter-optimization` branch URL
in Colab. No generated data, checkpoints or credentials are required in the repository.

## Recorded final result

The final run completed from fresh downloads through held-out evaluation. The split audit verified that every bag was assigned once and that recording IDs, group IDs and exact feature fingerprints did not overlap across splits. The soundscape test consists of 113 annotated intervals in 10 recordings.

The selected model uses the one-layer 128-unit attention MIL head, asymmetric loss (negative focusing 1 and margin 0.02), soundscape weight 4, rating ratio 0.5 and rare-class exponent 0.5. The mean source-balanced validation AP across seeds 42–44 was **0.78593** for the selected weight configuration and **0.77230** for the BCE baseline. The checkpoints used for testing were both trained with seed 42.

| Held-out soundscape metric | Baseline | Selected |
|---|---:|---:|
| Macro AP | 0.54066 | 0.54944 |
| Macro ROC AUC | 0.82953 | 0.85047 |
| Micro F1 at the validation-selected threshold | 0.60097 | 0.56098 |
| Validation-selected threshold | 0.37 | 0.59 |
| Micro F1 at threshold 0.50 | 0.58725 | 0.57732 |

See the [full metrics](results/clean_run/comparison.csv), [weight study](results/clean_run/weight_comparison.csv), [final selection](results/clean_run/selection.json) and [checkpoint digests](results/clean_run/frozen_setup.json).
The ONNX CPU deployment was submitted to Kaggle with a BCE-trained checkpoint of the same architecture and weighting. That submission scored 0.89728 private and 0.88336 public ROC AUC. The selected asymmetric-loss checkpoint has local results in the table above.

## Independent reproduction

For manual execution, start with an empty data directory in the notebook's working directory, accept the competition rules with your Kaggle account, and run Parts 1–5 in order. Keep the full-data setting, training seeds and validation protocol at their defaults. For an interrupted search, rerun the paused cell before continuing. On Colab, use persistent storage for the working directory if the runtime may be reset.

For the optional automated check on Ubuntu/WSL with Python 3.12, an NVIDIA GPU and pip access, open a terminal in this repository and run:

    bash Start-CleanRun.sh

The launcher creates a new virtual environment and an isolated notebook working directory under `~/buzby-coursework-verification`. You may set `BUZBY_VERIFY_ROOT` to an empty location on a larger disk. It downloads the competition data and the specified Perch model, regenerates embeddings, and runs all notebook stages. The first launch refuses a nonempty run directory. Keep the terminal open. Progress is written to `progress.log`, and the saved notebook is `run/executed.ipynb`. Interrupt with Ctrl+C. When continuing a timed or interrupted run, use:

    bash Start-CleanRun.sh --resume

The launcher resumes the notebook copy saved when the run started. To run a newer notebook from fresh downloads, select a new `BUZBY_VERIFY_ROOT`. If a stage pauses, remove the relevant STOP file if you created one, then resume until Part 5 completes. The run writes its own metrics and checkpoint digests under `run/data/prepared/coursework_balanced_hpo/controlled_weights/final_evaluation/`.

The launcher also saves `run/reproduction.json`, a diagnostic comparison against the archived verification fixture in `results/coursework_final/`. The final results cited in this README and the report come from the completed full run and are stored in `results/clean_run/`. The full export fingerprint includes the Perch path and exact feature bytes. Floating-point changes across environments or resumed training can affect early stopping and model selection.

To rebuild the report, keep the official NIPS 2016 style file (nips_2016.sty) beside Report.tex and run pdfLaTeX twice. The original project code is provided under the [GNU General Public License, version 3](LICENSE). Competition recordings and the pretrained encoder are distributed by their respective providers under their own terms.
