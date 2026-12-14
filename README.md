# BirdCLEF+ 2026 – Wildlife Recognition in Five-Second Soundscapes

**Megajánlott jegyért**

## Team information

**Team name:** buzby

| Name | Neptun code |
|---|---|
| Dénes Péter István | PO6MVA |
| Szentpéteri Botond | GTRQBY |
| Barbély László | TZEWBC |

[Project notebook](Birdclef_Buzby.ipynb) · [Written report (PDF)](Report.pdf) · [LaTeX source](Report.tex) · [Final experimental results](results/clean_run/)

## Project overview

This project addresses the [BirdCLEF+ 2026 Kaggle competition](https://www.kaggle.com/competitions/birdclef-2026), which focuses on identifying wildlife species from environmental audio recordings. The objective is to predict the presence of 234 species, including birds, amphibians, insects, mammals and reptiles, within five-second audio intervals.

A central challenge is the difference between the available training annotations and the desired prediction resolution. Most training recordings provide species labels for the entire recording without specifying when each species is audible.

To address this problem, we use a frozen pretrained Google Perch v2 audio encoder to extract acoustic embeddings and train a multi-label Multiple Instance Learning (MIL) classifier with species-specific attention pooling. This allows the model to learn from recording-level annotations while producing predictions for individual five-second windows.

The project investigates how model architecture, loss functions, training sample weights and class imbalance affect classification performance, with particular emphasis on generalization to annotated environmental soundscapes.

### Project structure

The [project notebook](Birdclef_Buzby.ipynb) contains five parts.

| Part | Description |
|---|---|
| **1. Data exploration** | Dataset acquisition, statistical analysis, label distribution and audio visualization. |
| **2. Data preparation** | Audio preprocessing, Perch v2 embedding extraction, target encoding and group-aware train/validation/test splitting. |
| **3. Baseline model** | Implementation, training and validation of an attention-based MIL classifier using binary cross-entropy. |
| **4. Hyperparameter optimization** | Randomized search, successive halving, boundary refinement, multi-seed confirmation and controlled training-weight experiments. |
| **5. Final evaluation** | Validation-based threshold selection, held-out testing, performance comparison and interpretation of the results. |

### Dataset split

A training clip forms one bag of five-second windows. Each annotated five-second soundscape interval forms its own single-window bag. Part 2 keeps bags from the same recording or with identical cached Perch embeddings together, including indirect matches.

The split targets 70% training, 15% validation and 15% test bags separately for each source. The algorithm assigns every bag once and uses primary and secondary labels to balance species coverage. Where feasible, it moves whole groups to improve evaluation coverage while preserving training coverage and source bag counts.

Location, date and source URL are outside the grouping criteria, so different splits may share acoustic environments. Parts 3–5 reuse the same split. The test set remains reserved for Part 5.

## Main results

The complete pipeline was executed from fresh data downloads through final held-out evaluation. All local results presented below originate from the recorded full-data experiments.

### Model selection

The baseline and optimized models share the same 128-unit attention MIL architecture. Hyperparameter optimization and a subsequent controlled weight study identified a configuration using asymmetric loss and adjusted training weights.

| Parameter | Baseline | Selected model |
|---|---|---|
| Hidden units | 128 | 128 |
| Activation | ReLU | ReLU |
| Dropout | 0.2 | 0.2 |
| Pooling | Attention | Attention |
| Loss function | BCE | Asymmetric (negative focusing 1, margin 0.02) |
| Soundscape weight | 1 | 4 |
| Rating weight ratio | 1 | 0.5 |
| Rare-class exponent | 0 | 0.5 |

The mean source-balanced validation macro AP across three training seeds (42, 43 and 44) increased from **0.77230 to 0.78593**.

### Held-out soundscape evaluation

The final soundscape test set contains 113 annotated five-second intervals from 10 distinct held-out recordings, with 36 species eligible for macro AP and ROC AUC evaluation. The split audit confirmed that each bag was assigned once and that recording IDs, group IDs and exact feature fingerprints did not overlap across splits.

Both test checkpoints were trained with seed 42. Precision, recall and F1 use each model's validation-selected threshold unless otherwise stated.

| Metric | Baseline | Selected model |
|---|---:|---:|
| Macro Average Precision | 0.54066 | **0.54944** |
| Macro ROC AUC | 0.82953 | **0.85047** |
| Binary Cross-Entropy ↓ | 0.06504 | **0.04877** |
| Micro Precision | **0.83036** | 0.70498 |
| Micro Recall | **0.47089** | 0.46582 |
| Micro F1 | **0.60097** | 0.56098 |
| Micro F1 at threshold 0.50 | **0.58725** | 0.57732 |
| Validation-selected threshold | 0.37 | 0.59 |

The selected model achieved better ranking performance and lower binary cross-entropy on the held-out soundscape data. However, its precision and F1 score decreased at the validation-selected decision threshold.

The limited number of held-out recordings introduces uncertainty into these estimates, particularly for rare species.

### Kaggle evaluation

A CPU-compatible ONNX inference pipeline was evaluated on Kaggle using a BCE-trained checkpoint with the same architecture and weighting configuration.

| Leaderboard | ROC AUC |
|---|---:|
| Public | 0.88336 |
| Private | **0.89728** |

The final asymmetric-loss model was evaluated locally. The Kaggle scores correspond to the earlier BCE-trained checkpoint.

### Experimental records

The final experimental results are available in [`results/clean_run/`](results/clean_run/).

- [Full evaluation metrics](results/clean_run/comparison.csv)
- [Controlled weight comparison](results/clean_run/weight_comparison.csv)
- [Model selection results](results/clean_run/selection.json) and [training seed comparison](results/clean_run/seed_comparison.csv)
- [Frozen model configurations and checkpoint hashes](results/clean_run/frozen_setup.json)
- [Dataset split verification](results/clean_run/split_audit.json) and [species coverage](results/clean_run/split_coverage.csv)
- [Software environment](results/clean_run/environment.json)

## Data sources

- Competition data from [BirdCLEF+ 2026 on Kaggle](https://www.kaggle.com/competitions/birdclef-2026), downloaded with the
  Kaggle API (`kagglehub`). Training clips come from public sound archives (e.g. iNaturalist); each clip's archive,
  author, original URL and Creative Commons license are listed in `train.csv` (`collection`, `author`, `url`, `license`).
  Use of the data follows the competition rules.
- Pretrained [Google Perch v2](https://www.kaggle.com/models/google/bird-vocalization-classifier/tensorFlow2/perch_v2/2)
  (Kaggle Models).

## Running the project

The complete training and evaluation pipeline is implemented in [Birdclef_Buzby.ipynb](Birdclef_Buzby.ipynb). No previously generated embeddings, trained checkpoints or externally supplied dataset splits are required.

The recorded experimental results can be inspected directly in [`results/clean_run/`](results/clean_run/) without executing the notebook.

### Hardware and software requirements

- Internet access and sufficient storage for the competition dataset (approximately 16 GB) and generated embeddings.
- A Kaggle account with the competition rules accepted.
- A Kaggle API token for that account.
- GPU support for full-dataset feature extraction.

The following software environment was used for the recorded experiments.

| Package | Version |
|---|---|
| Python | 3.12.3 |
| TensorFlow | 2.21.0 |
| Keras | 3.13.2 |
| NumPy | 2.4.6 |
| pandas | 2.2.3 |
| scikit-learn | 1.6.1 |
| Matplotlib | 3.11.2 |

Additional package versions are listed in [requirements-tested.txt](requirements-tested.txt).

### Option 1 – Google Colab

1. Open [Birdclef_Buzby.ipynb in Google Colab](https://colab.research.google.com/github/DPI3/BridCLEF-team-buzby/blob/main/Birdclef_Buzby.ipynb).
2. Select a GPU runtime under **Runtime → Change runtime type**.
3. Create a Colab secret named `KAGGLE_API_TOKEN` and enable notebook access, or enter the token when prompted.
4. Execute all notebook cells sequentially.

Use persistent storage for the working directory if the runtime may be reset during execution.

### Option 2 – Local execution

1. Create a dedicated Python 3.12 environment with GPU-compatible TensorFlow.
2. Install the reference dependencies.

   ```bash
   python -m pip install -r requirements-tested.txt
   ```

3. Open `Birdclef_Buzby.ipynb` in Jupyter or VS Code using the corresponding Python kernel.
4. Provide `KAGGLE_API_TOKEN` through an environment variable, a local UTF-8 `.env` file or the interactive hidden prompt. Never commit your token.
5. Execute all cells sequentially.

The notebook automatically installs missing dependencies and reuses previously downloaded data when available.

### Training and evaluation settings

The default notebook settings reproduce the experimental protocol used in the report.

| Parameter | Default value | Purpose |
|---|---|---|
| `ALLOW_CPU` | `False` | Require GPU for feature extraction |
| `PILOT_FILES_PER_SOURCE` | `None` | Process the complete dataset |
| `SPLIT_SEED` | `42` | Reproducible dataset partitioning |
| `SEARCH_SEED` | `20261212` | Reproducible hyperparameter sampling |
| `TRAINING_SEEDS` | `[42, 43, 44]` | Multi-seed model comparison |
| `MAX_EPOCHS` | `20` | Maximum epochs per full-budget trial |
| `TIME_LIMIT_HOURS` | `6` | Time limit per stage invocation |
| `RUN_FINAL_TEST` | `True` | Enable final held-out evaluation |

Keep these settings unchanged when reproducing the reported experiments.

For a small-scale functionality check without a GPU, set `ALLOW_CPU = True` in the Part 2 settings and `PILOT_FILES_PER_SOURCE = 20` in Section 8. A pilot run may contain insufficient independent groups for complete training and evaluation. Use a separate working directory for pilot runs.

### Execution workflow

| Step | Notebook section | Output |
|---|---|---|
| 1 | Part 1 | Downloaded dataset and exploratory analysis |
| 2 | Part 2 | Perch embeddings and fixed dataset splits |
| 3 | Part 3 | Trained baseline and validation metrics |
| 4 | Sections 4.1–4.3 | Hyperparameter search and candidate selection |
| 5 | Section 4.4 | Controlled weight comparison |
| 6 | Part 5 | Final test metrics, predictions and visualizations |

The final evaluation uses the baseline and selected model checkpoints trained with seed 42. Decision thresholds are determined exclusively on the validation set.

By default, Parts 3–5 save each training configuration and seed separately under `data/prepared/coursework_balanced_hpo/`. Generated files include the model, class mapping, settings, split manifests, training history, predictions and evaluation results.

The final evaluation writes its results to `data/prepared/coursework_balanced_hpo/controlled_weights/final_evaluation/`.

### Optional uv environment

If you use the repository's existing [uv](https://docs.astral.sh/uv/) environment, run `uv sync` and select its `.venv` kernel. The versions in [`uv.lock`](uv.lock) differ from those used for the recorded experiments. For the reference versions, use the dedicated environment described above.

## Repository files

| File | Description |
|---|---|
| [`Birdclef_Buzby.ipynb`](Birdclef_Buzby.ipynb) | Complete implementation of the five-part experimental pipeline. |
| [`Report.pdf`](Report.pdf) | Final written report. |
| [`Report.tex`](Report.tex) | LaTeX source of the written report. |
| [`nips_2016.sty`](nips_2016.sty) | Formatting template required to compile the report. |
| [`coursework_hpo.py`](coursework_hpo.py) | Reusable Python implementation of the training, optimization and evaluation functions. |
| [`clean_run.py`](clean_run.py) | Automated execution and reproducibility verification. |
| [`Start-CleanRun.sh`](Start-CleanRun.sh) | Environment setup and execution script for Ubuntu/WSL. |
| [`requirements-tested.txt`](requirements-tested.txt) | Reference package versions used in the recorded experiments. |
| [`results/clean_run/`](results/clean_run/) | Final experimental results, model configurations and verification records. |
| [`pyproject.toml`](pyproject.toml), [`uv.lock`](uv.lock) | Optional development environment. |
| [`.gitignore`](.gitignore) | Excludes downloaded datasets, credentials and local environments. |

### Experimental history

The [`results/clean_run/`](results/clean_run/) directory contains the final experimental results referenced throughout the [written report](Report.pdf).

The other [result directories](results/) document earlier development stages, including alternative dataset splits, optimization objectives and model configurations. Their numerical results may differ from the final experiments.

## Training, hyperparameter optimization and evaluation

### Baseline and validation objective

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

#### Live progress

Sections 4.3 and 4.4 each display a live progress bar in the execution cell output.
It shows the current phase, configuration, seed, and epoch, plus finished and failed
jobs. A job is one configuration/seed/epoch-budget combination, so successive halving
can count a promoted configuration at multiple budgets. Existing checkpoints and saved
results are counted when their jobs enter the plan. The ETA estimates the time left
for currently planned work based on measured epoch durations and pending epoch budgets.
The estimated total can change as early stopping, promotions and new refinements
resolve. The weight study adds any additional challenger seeds after the grid is scored.

#### Pause and resume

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

### Controlled weight comparison (Section 4.4)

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

## Independent reproduction

### Reproducibility considerations

Dataset partitioning, hyperparameter sampling and training seeds are explicitly defined. Model configurations, checkpoint hashes, software versions and split verification records are stored alongside the [experimental results](results/clean_run/).

Small numerical differences may occur across hardware platforms, software environments and resumed training sessions due to floating-point arithmetic and nondeterministic GPU operations.

For a fresh manual run, start in a working directory with an empty `data/` folder and follow [Running the project](#running-the-project) with the default settings. To continue an interrupted run, follow [Pause and resume](#pause-and-resume).

### Automated check on Ubuntu or WSL

With Python 3.12, an NVIDIA GPU and pip access, open a terminal in the repository root and run the [launcher](Start-CleanRun.sh).

    bash Start-CleanRun.sh

The launcher creates a new virtual environment and an isolated notebook working directory under `~/buzby-coursework-verification`. You may set `BUZBY_VERIFY_ROOT` to an empty location on a larger disk. It downloads the competition data and the specified Perch model, regenerates embeddings, and runs all notebook stages. The first launch refuses a nonempty run directory. Keep the terminal open. Progress is written to `progress.log`, and the saved notebook is `run/executed.ipynb`. Press Ctrl+C to interrupt execution. Use the following command to continue after an interruption or time limit.

    bash Start-CleanRun.sh --resume

The launcher resumes the saved copy of `Birdclef_Buzby.ipynb` in the run directory. To run a newer notebook from fresh downloads, select a new `BUZBY_VERIFY_ROOT`. If a stage pauses, remove the relevant STOP file if you created one, then resume until Part 5 completes. The run writes its own metrics and checkpoint digests under `run/data/prepared/coursework_balanced_hpo/controlled_weights/final_evaluation/`.

The launcher writes `run/reproduction.json` using the same [final metrics](results/clean_run/comparison.csv) and [frozen model settings](results/clean_run/frozen_setup.json) as the report. It matches rows by model, split and source. Each numeric delta is the rerun value minus the recorded value. The archived experiments remain available for historical comparison.

The diagnostic also compares [split coverage](results/clean_run/split_coverage.csv), including recording counts and eligible species, and the full export fingerprint. The fingerprint includes the Perch path and exact feature bytes, so it can differ even when the same recordings are in each split.

The recorded run has no separate sample assignment digest or ordered class list. The launcher reports `bag_assignments_match` and `class_order_matches` as `null` and explains why in `unavailable_checks`. Equal counts alone cannot establish that the assignments or class order are identical.

## Report and licensing

To rebuild the report, keep [`nips_2016.sty`](nips_2016.sty) beside [`Report.tex`](Report.tex) and run pdfLaTeX twice.

The original project code is provided under the [GNU General Public License, version 3](LICENSE). Competition recordings and the pretrained encoder are distributed by their respective providers under their own terms.

## Use of artificial intelligence

Generative AI tools, including ChatGPT and Codex, were used throughout the project to assist with implementation, debugging, technical discussions and documentation.

A detailed declaration of AI usage and the authors' responsibilities is provided at the end of the [written report](Report.pdf).
