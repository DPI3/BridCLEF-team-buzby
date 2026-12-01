# Team information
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
  padding is masked. Training uses binary cross-entropy, Adam, validation-based early stopping and a saved best checkpoint.

Part 3 creates its own group-held-out training and validation split from the Part 2 manifest and downloaded metadata.
Linked recordings stay together using recording IDs, repeated source URLs, available rounded coordinates and soundscape site/day metadata.
Part 2 test examples and all groups connected to them are excluded from model development. These metadata proxies reduce overlap but do not
guarantee independent environments. Validation reports ROC AUC, average precision and precision/recall/F1, including source and species breakdowns.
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
1. Open the notebook with the **Open in Colab** badge at its top.
2. Choose a GPU runtime (Runtime → Change runtime type) for the full Perch export in Part 2.
3. Add a Colab secret named `KAGGLE_API_TOKEN` and turn on notebook access, or enter the token in the hidden prompt when asked.
4. Run all cells from top to bottom. The first code cell installs missing packages. The data (~16 GB) is downloaded when not already available.
5. Part 3 uses the data and embeddings prepared earlier in the same notebook; it saves each training run in a separate results folder.


## 2. Run locally
1. Open `Milestone_2.ipynb` in VS Code or Jupyter with a Python 3.12 or 3.13 kernel.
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
By default, Parts 3–5 use `data/prepared/coursework_hpo_final/`, with a separate directory for each configuration and training seed.
It saves the model, class mapping, settings, generated split manifests, training history, predictions and evaluation results.
These are generated outputs, not additional input files needed to run the notebook.

# Repository files
| File | Description |
|---|---|
| `Milestone_2.ipynb` | Full pipeline: data preparation, Perch features, baseline, hyperparameter search and final evaluation (Parts 1–5). |
| `coursework_hpo.py` | Matching reusable functions for scripted execution; not required by the notebook. |
| `requirements-tested.txt` | Optional reference package versions for a dedicated environment. |
| `results/` | Compact recorded search, evaluation and verification outputs; not required inputs. |
| `pyproject.toml`, `uv.lock` | Optional repository environment (install with `uv sync`); the notebook installs missing packages itself. |
| `.gitignore` | Keeps the data, `.env` and virtual environments out of git. |
| `data/` *(not in git)* | Downloaded competition data, metadata caches, and the prepared dataset in `data/prepared/`. |
| `.env` *(not in git)* | Your Kaggle token (`KAGGLE_API_TOKEN=...`). |


## Hyperparameter optimization (Parts 4–5)

Part 3 provides reusable data loading, model construction, training and evaluation functions and runs the unchanged baseline.
Part 4 reuses these functions for twelve configurations: the baseline and eleven seeded random samples.

| Hyperparameter | Search space |
|---|---|
| Hidden units | 64, 128, 256 |
| Learning rate | Log-uniform between 0.0003 and 0.003 |
| Dropout | 0.0, 0.2, 0.4 |
| Batch size | 8, 16, 32 |

Every configuration receives up to 20 epochs, with early-stopping patience 4. Each checkpoint is selected by minimum validation BCE.
Configurations are compared by exact validation macro average precision. The data split (seed 42) is generated once and checked with a hash.
The search seed is 20261130. The initial trials use training seed 42. The top two non-baseline configurations and the baseline are repeated
with seeds 43 and 44, and the final configuration is selected by the largest mean macro AP across all three seeds. Report the standard deviation
as well. The final artifact uses seed 42; training seeds are not selected for their best individual result. The complete plan has 18 training runs.

Run the notebook in order. Part 4 reuses the already completed Part 3 baseline in the same results directory. Each search invocation has a
three-hour time budget. If it pauses, rerun the search cell to continue. To stop gracefully, create an empty `STOP` file inside `HPO_DIR`;
remove it before resuming. Completed epochs retain model weights and optimizer state. An interrupted partial epoch repeats, and resumed
random streams need not be bitwise identical to an uninterrupted run. Saved results are checked against the configuration and split.

Outputs include `plan.json`, `environment.json`, `STATUS.json`, `leaderboard.csv`, per-trial learning curves and validation predictions,
source/species metrics, a search plot, `seed_comparison.csv` and `selection.json`. The latter two appear after the search and seed confirmations
complete. Failed jobs are logged and retried on a later invocation; incomplete searches do not publish a final winner.

Part 5 evaluates the baseline and selected seed-42 checkpoint on training, validation and test examples with dropout disabled.
The final cell uses `RUN_FINAL_TEST = True` and requires a completed selection. It first verifies sample, recording and metadata-group
separation and records checkpoint hashes. Set the switch to `False` when you only want to inspect the code. Completed split evaluations
are reused on resume; no new training is performed.
The exclusion buffer is not added to the test set. Do not select or retune hyperparameters using test scores. Validation scores from the search
are development estimates rather than independent test performance. Report applicable limitations when interpreting test results.

The notebook contains all required code. `coursework_hpo.py` contains the same function definitions for local scripted execution;
the notebook does not import it. Generated data, checkpoints and credentials are not required repository inputs.
The exact package versions used for a run are saved in `environment.json`; Python 3.12 or 3.13 is recommended for the notebook environment.

Until this development branch is merged, the Colab badge opens the existing `main` version. To review the new notebook before merging,
open its `hyperparameter-optimization` branch URL in Colab.

### Final comparison outputs
`final_evaluation/` contains the frozen setup and checkpoint hashes, split overlap audit, class coverage,
`comparison.csv` / `comparison.json`, per-model probabilities and species metrics, and three comparison figures.
The notebook displays these figures and metric tables in Part 5. Both models use exactly the same examples and class eligibility rules.
The test is held out from this search. Metadata links do not establish universal environmental independence.
The figures are descriptive; they are not used to select new species specialists or adjust hyperparameters.

## Reproducibility verification

The recorded environment uses Python 3.12.3, TensorFlow 2.21.0, Keras 3.13.2, NumPy 2.4.6,
pandas 2.2.3 and scikit-learn 1.6.1. The complete checked top-level package list is in
`requirements-tested.txt`. In a dedicated Python environment, install these with
`python -m pip install -r requirements-tested.txt` and select that environment as the notebook kernel.
This reference file is optional and is separate from the existing `uv` environment. A compatible GPU-enabled runtime is still needed
for the default full Perch export; package versions alone do not configure the GPU driver. The notebook bootstrap installs missing packages,
but it does not replace already-installed versions.

All code cells passed syntax checks. Parts 3–5 were executed in order in a fresh Python process, from a folder containing only the notebook
and access to the prepared Part 2 data and saved runs. No import of `coursework_hpo.py` was needed. Completed trials were reused without
changing model weights, training histories or the selected configuration. Test inference was also recomputed directly from both saved models,
and the metrics matched the published values within an absolute tolerance of 1e-7.

This check reused existing prepared data and completed training artifacts. It did not repeat the full competition download, Perch embedding
export or all 18 training runs. Earlier training and stop/resume checks complement this verification. The machine-readable verification
record is `results/reproducibility/verification.json`.
