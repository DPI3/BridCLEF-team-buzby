# %% 3.1 Configuration and reproducibility
import os

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
import gc
import json
import time
import hashlib
import math
import traceback
import platform
import importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt
from IPython.display import display
from sklearn.metrics import average_precision_score, precision_recall_fscore_support, roc_auc_score

BASELINE_CONFIG = dict(hidden_units=128, learning_rate=0.001, dropout=0.2, batch_size=8)
SPLIT_SEED = 42
SEARCH_SEED = 20261130
TRAINING_SEEDS = [42, 43, 44]
MAX_EPOCHS = 20
PATIENCE = 4
THRESHOLD = 0.5


def write_json(path, value):
    """Publish complete JSON files, including progress, with an atomic rename."""
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    temp.replace(path)


def configure_tensorflow():
    tf.config.experimental.enable_op_determinism()
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass  # Part 2 may already have initialized the device.


# %% 3.2 Fixed data and split
def build_group_split(manifest, audio_metadata, classes, seed):
    """Keep linked recordings together; reserve Part 2 test-connected groups."""
    import re

    frame = manifest.sort_values("sample_id").reset_index(drop=True).copy()
    if not frame.sample_id.is_unique or frame.empty:
        raise ValueError("Expected unique prepared examples.")
    if not frame.source.isin(["audio", "soundscape"]).all():
        raise ValueError("Unexpected prepared source.")
    if not frame.split.isin(["train", "val", "test"]).all():
        raise ValueError("Run the train/validation/test preparation in Part 2 first.")
    metadata = audio_metadata.copy()
    metadata["filename"] = metadata.filename.astype(str).str.replace("\\", "/", regex=False)
    if not metadata.filename.is_unique:
        raise ValueError("Training metadata contains duplicate filenames.")
    lookup = metadata.set_index("filename").to_dict("index")
    parent = np.arange(len(frame))

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return int(index)

    seen = {}
    link_counts = {"recording": 0, "source_url": 0, "location": 0, "site_day": 0}
    for index, row in enumerate(frame.itertuples()):
        keys = [("recording", row.recording_id)]
        if row.source == "audio":
            info = lookup.get(row.filename)
            if info is None:
                raise ValueError(f"Missing original metadata for {row.filename}")
            url = str(info.get("url", "")).strip()
            if url.lower() not in ["", "nan", "none", "unknown"]:
                keys.append(("source_url", url))
            try:
                latitude, longitude = float(info.get("latitude", np.nan)), float(
                    info.get("longitude", np.nan)
                )
                if np.isfinite([latitude, longitude]).all():
                    keys.append(("location", f"{latitude:.2f},{longitude:.2f}"))
            except (TypeError, ValueError):
                pass  # Missing coordinates supply no environment link.
        else:
            match = re.search(r"_(S\d+)_(\d{8})_", row.filename)
            if match:
                keys.append(("site_day", "_".join(match.groups())))
        for kind, value in keys:
            key = (row.source, kind, value)
            if key in seen:
                left, right = find(index), find(seen[key])
                if left != right:
                    parent[max(left, right)] = min(left, right)
                    link_counts[kind] += 1
            else:
                seen[key] = index
    frame["audit_group"] = [find(i) for i in range(len(frame))]
    test_groups = set(frame.loc[frame.split.eq("test"), "audit_group"])
    excluded = frame[frame.audit_group.isin(test_groups)].copy()
    development = frame[~frame.audit_group.isin(test_groups)].reset_index(drop=True).copy()
    groups = sorted(development.audit_group.unique())
    if len(groups) < 3:
        raise ValueError("Fewer than three independent development groups; export more recordings.")

    # Balance per-species bag counts separately for audio and soundscapes.
    class_index = {label: i for i, label in enumerate(classes)}
    labels = [
        sorted(set(json.loads(a)) | set(json.loads(b)))
        for a, b in zip(development.primary_labels, development.secondary_labels)
    ]
    vectors = np.zeros((len(groups), 2 * len(classes) + 2), dtype=float)
    group_index = {group: i for i, group in enumerate(groups)}
    for row, targets in zip(development.itertuples(), labels):
        g = group_index[row.audit_group]
        source_index = int(row.source == "soundscape")
        for label in targets:
            vectors[g, source_index * len(classes) + class_index[label]] += 1
        vectors[g, 2 * len(classes) + source_index] += 1
    totals = vectors.sum(axis=0)
    scale = np.maximum(totals, 1)
    rarity = ((vectors[:, :-2] > 0) / np.maximum((vectors[:, :-2] > 0).sum(axis=0), 1)).sum(axis=1)
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(len(groups))
    order = shuffled[np.argsort(-rarity[shuffled], kind="stable")]
    sums = np.zeros((3, vectors.shape[1]))
    assignment = {}
    for g in order:
        costs = []
        for fold in range(3):
            candidate = sums.copy()
            candidate[fold] += vectors[g]
            costs.append(np.square((candidate - totals / 3) / scale).sum())
        chosen = int(np.argmin(costs))
        assignment[groups[g]] = chosen
        sums[chosen] += vectors[g]
    development["audit_fold"] = development.audit_group.map(assignment)
    development["model_split"] = np.where(development.audit_fold.eq(0), "val", "train")

    # A class occurring in only one group must remain learnable.
    label_sets = dict(zip(development.sample_id, map(set, labels)))
    represented = set().union(*label_sets.values())
    train_labels = set().union(
        *(label_sets[s] for s in development.loc[development.model_split.eq("train"), "sample_id"])
    )
    for label in sorted(represented - train_labels):
        candidates = development[development.sample_id.map(lambda s: label in label_sets[s])]
        group = int(candidates.audit_group.min())
        development.loc[development.audit_group.eq(group), "model_split"] = "train"
    if development.model_split.nunique() != 2:
        raise ValueError("Insufficient independent groups for nonempty training and validation.")
    return development, excluded, link_counts


def prepare_data(feature_dir, data_dir, output_dir):
    """Generate one fixed split and retain the original reserved test separately."""
    feature_dir, data_dir, output_dir = map(Path, (feature_dir, data_dir, output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    classes = json.loads((feature_dir / "class_names.json").read_text())
    feature_config = json.loads((feature_dir / "config.json").read_text())
    if feature_config.get("representation") != "perch_v2_frozen_embeddings" or feature_config.get(
        "shape_per_window"
    ) != [1536]:
        raise ValueError("Run the Perch export in Part 2 first.")
    if len(set(classes)) != len(classes):
        raise ValueError("Duplicate class names.")
    manifest = pd.read_csv(feature_dir / "manifest.csv", keep_default_na=False)
    original = pd.read_csv(data_dir / "train.csv", keep_default_na=False)
    development, excluded, links = build_group_split(manifest, original, classes, SPLIT_SEED)
    frames = {
        s: development[development.model_split.eq(s)].reset_index(drop=True)
        for s in ["train", "val"]
    }
    # Buffer examples connected to test groups are not extra test observations.
    frames["test"] = excluded[excluded.split.eq("test")].reset_index(drop=True)
    for column in ["sample_id", "recording_id", "audit_group"]:
        for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
            assert not set(frames[a][column]) & set(frames[b][column]), (a, b, column)
    payload = "".join(frames[s].to_csv(index=False) for s in ["train", "val", "test"]) + json.dumps(
        classes
    )
    digest = hashlib.sha256(payload.encode()).hexdigest()
    hash_file = output_dir / "split_hash.txt"
    if hash_file.exists() and hash_file.read_text() != digest:
        raise ValueError("Data or split changed. Use a new experiment directory.")
    hash_file.write_text(digest)
    for split, frame in frames.items():
        frame.to_csv(output_dir / f"{split}_manifest.csv", index=False)
    excluded.to_csv(output_dir / "excluded_test_connected.csv", index=False)
    write_json(
        output_dir / "split_summary.json",
        dict(
            seed=SPLIT_SEED,
            counts={s: len(f) for s, f in frames.items()},
            group_links=links,
            excluded_test_connected=len(excluded),
            limitation="Metadata proxies do not prove historical test independence or detect all audio duplicates.",
        ),
    )
    write_json(output_dir / "class_names.json", classes)
    write_json(output_dir / "feature_config.json", feature_config)
    write_json(
        output_dir / "environment.json",
        dict(
            python=platform.python_version(),
            packages={
                name: importlib.metadata.version(name)
                for name in ["tensorflow", "keras", "numpy", "pandas", "scikit-learn", "matplotlib"]
            },
            gpu_devices=[device.name for device in tf.config.list_physical_devices("GPU")],
        ),
    )
    return dict(feature_dir=feature_dir, classes=classes, frames=frames, split_hash=digest)


# %% 3.3 Complete bags and padded batches
def read_example(row, data):
    path = (data["feature_dir"] / row.feature_file).resolve()
    if path.parent != data["feature_dir"].resolve():
        raise ValueError("Unexpected embedding path")
    with np.load(path, allow_pickle=False) as saved:
        if (
            saved["sample_id"].item() != row.sample_id
            or saved["recording_id"].item() != row.recording_id
        ):
            raise ValueError("Saved identifiers differ from the manifest")
        x = saved["features"].astype(np.float32)
        primary = saved["primary_target"].astype(np.float32)
        secondary = saved["secondary_target"].astype(np.float32)
    if x.shape != (int(row.n_windows), 1536) or not np.isfinite(x).all():
        raise ValueError("Invalid embedding")
    for target, column in [(primary, "primary_labels"), (secondary, "secondary_labels")]:
        if target.shape != (len(data["classes"]),) or not np.isin(target, [0, 1]).all():
            raise ValueError("Invalid labels")
        if {data["classes"][i] for i in np.flatnonzero(target)} != set(json.loads(row[column])):
            raise ValueError("Target labels differ from the manifest")
    return x, np.maximum(primary, secondary)


def make_dataset(data, split, config, seed, shuffle=False):
    frame = data["frames"][split]

    def read_index(index):
        x, y = read_example(frame.iloc[int(index)], data)
        return x, np.ones(len(x), dtype=bool), y

    def load_index(index):
        x, mask, y = tf.numpy_function(read_index, [index], [tf.float32, tf.bool, tf.float32])
        x.set_shape([None, 1536])
        mask.set_shape([None])
        y.set_shape([len(data["classes"])])
        return {"features": x, "mask": mask}, y

    ds = tf.data.Dataset.range(len(frame))
    if shuffle:
        ds = ds.shuffle(len(frame), seed=seed, reshuffle_each_iteration=True)
    ds = ds.map(load_index, num_parallel_calls=2, deterministic=True)
    ds = ds.padded_batch(
        config["batch_size"],
        padded_shapes=({"features": [None, 1536], "mask": [None]}, [len(data["classes"])]),
        padding_values=({"features": np.float32(0), "mask": False}, np.float32(0)),
    )
    ds = ds.apply(
        tf.data.experimental.assert_cardinality(math.ceil(len(frame) / config["batch_size"]))
    )
    return ds.prefetch(2)


# %% 3.4 Submitted attention MIL architecture
@tf.keras.utils.register_keras_serializable(package="BirdCLEF")
class MaskedAttentionPooling(tf.keras.layers.Layer):
    """Pool window scores per species while excluding padded windows."""

    def __init__(self, mode="attention", **kwargs):
        super().__init__(**kwargs)
        if mode != "attention":
            raise ValueError("Expected attention pooling.")
        self.mode = mode

    def call(self, inputs):
        scores, logits, mask = inputs
        tf.debugging.assert_equal(tf.reduce_all(tf.reduce_any(mask, axis=1)), True)
        masked_logits = tf.where(mask[..., None], logits, tf.cast(-1e9, logits.dtype))
        weights = tf.nn.softmax(masked_logits, axis=1)
        weights = tf.where(mask[..., None], weights, tf.zeros_like(weights))
        return tf.reduce_sum(weights * scores, axis=1), weights

    def compute_output_shape(self, input_shape):
        shape = input_shape[0]
        return (shape[0], shape[2]), shape

    def get_config(self):
        return {**super().get_config(), "mode": self.mode}


def build_model(config, n_classes, seed):
    """Use the same window MLP for every real window of every recording."""
    tf.keras.utils.set_random_seed(seed)
    features = tf.keras.Input(shape=(None, 1536), name="features")
    mask = tf.keras.Input(shape=(None,), dtype=tf.bool, name="mask")
    hidden = tf.keras.layers.Dense(config["hidden_units"], activation="relu", name="window_hidden")(
        features
    )
    hidden = tf.keras.layers.Dropout(config["dropout"], seed=seed, name="window_dropout")(hidden)
    scores = tf.keras.layers.Dense(
        n_classes, activation="sigmoid", dtype="float32", name="window_scores"
    )(hidden)
    logits = tf.keras.layers.Dense(n_classes, dtype="float32", name="attention_logits")(hidden)
    pooled, _ = MaskedAttentionPooling(mode="attention", name="bag_pooling")([scores, logits, mask])
    return tf.keras.Model({"features": features, "mask": mask}, pooled, name="perch_attention_mil")


def compiled_model(config, n_classes, seed):
    model = build_model(config, n_classes, seed)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config["learning_rate"], clipnorm=1.0),
        loss=tf.keras.losses.BinaryCrossentropy(),
        metrics=[tf.keras.metrics.AUC(curve="PR", name="micro_pr_auc", num_thresholds=200)],
        jit_compile=False,
    )
    return model


# %% 3.5 Resumable training
def check_stop(root, deadline):
    if (Path(root) / "STOP").exists() or time.monotonic() >= deadline:
        raise InterruptedError("Stop requested or session time budget reached")


def train_model(
    config, data, run_dir, seed, root, deadline, max_epochs=MAX_EPOCHS, patience=PATIENCE
):
    """Start a fresh trial, or restore its last completed epoch and optimizer."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    identity = dict(
        config=config,
        seed=seed,
        split_hash=data["split_hash"],
        max_epochs=max_epochs,
        patience=patience,
    )
    if (run_dir / "config.json").exists():
        if json.loads((run_dir / "config.json").read_text()) != identity:
            raise ValueError("Trial settings changed")
    else:
        write_json(run_dir / "config.json", identity)
    tf.keras.backend.clear_session()
    gc.collect()
    tf.keras.utils.set_random_seed(seed)
    state_file = run_dir / "epoch_state.json"
    state = (
        json.loads(state_file.read_text())
        if state_file.exists()
        else dict(epoch=0, best=1e30, wait=0, history=[])
    )
    model = (
        tf.keras.models.load_model(run_dir / f"resume_{state['epoch']}.keras")
        if state["epoch"]
        else compiled_model(config, len(data["classes"]), seed)
    )

    class CheckpointProgress(tf.keras.callbacks.Callback):
        def on_train_batch_begin(self, batch, logs=None):
            check_stop(root, deadline)

        def on_test_batch_begin(self, batch, logs=None):
            check_stop(root, deadline)

        def on_epoch_end(self, epoch, logs=None):
            logs = {k: float(v) for k, v in logs.items()}
            if not all(np.isfinite(v) for v in logs.values()):
                raise FloatingPointError(logs)
            previous = state["epoch"]
            state["epoch"] = epoch + 1
            state["history"].append(logs)
            if logs["val_loss"] < state["best"]:
                state["best"] = logs["val_loss"]
                state["wait"] = 0
                self.model.save(run_dir / "best_model.keras")
            else:
                state["wait"] += 1
            self.model.save(run_dir / f"resume_{state['epoch']}.keras")
            write_json(state_file, state)
            pd.DataFrame(state["history"]).to_csv(run_dir / "history.csv", index=False)
            if previous:
                (run_dir / f"resume_{previous}.keras").unlink(missing_ok=True)
            write_json(
                Path(root) / "STATUS.json",
                dict(
                    phase="training",
                    job=run_dir.name,
                    completed_epochs=state["epoch"],
                    val_loss=logs["val_loss"],
                ),
            )
            if state["wait"] >= patience:
                self.model.stop_training = True

    if state["epoch"] < max_epochs and state["wait"] < patience:
        model.fit(
            make_dataset(data, "train", config, seed, True),
            validation_data=make_dataset(data, "val", config, seed),
            initial_epoch=state["epoch"],
            epochs=max_epochs,
            callbacks=[CheckpointProgress()],
            verbose=2,
        )
    check_stop(root, deadline)
    del model
    gc.collect()
    return tf.keras.models.load_model(run_dir / "best_model.keras", compile=False), state


# %% 3.6 Shared evaluation
def evaluate_source(truth, probabilities, source):
    """Report ranking metrics only for classes with the required support."""
    positives = truth.sum(axis=0)
    ap_eligible = positives > 0
    auc_eligible = (positives > 0) & (positives < len(truth))
    decisions = probabilities >= THRESHOLD
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, decisions, average="micro", zero_division=0
    )
    auc = [roc_auc_score(truth[:, i], probabilities[:, i]) for i in np.flatnonzero(auc_eligible)]
    ap = [
        average_precision_score(truth[:, i], probabilities[:, i])
        for i in np.flatnonzero(ap_eligible)
    ]
    clipped = np.clip(probabilities.astype(np.float64), 1e-7, 1 - 1e-7)
    return {
        "source": source,
        "examples": len(truth),
        "macro_roc_auc": float(np.mean(auc)) if auc else None,
        "macro_average_precision": float(np.mean(ap)) if ap else None,
        "roc_auc_eligible_classes": int(auc_eligible.sum()),
        "average_precision_eligible_classes": int(ap_eligible.sum()),
        "micro_precision": float(precision),
        "micro_recall": float(recall),
        "micro_f1": float(f1),
        "binary_crossentropy": float(
            -(truth * np.log(clipped) + (1 - truth) * np.log1p(-clipped)).mean()
        ),
        "threshold": THRESHOLD,
    }


def evaluate_model(model, data, split, config, seed, run_dir, root, deadline):
    """Evaluate with dropout disabled and retain probabilities for later analysis."""
    probabilities = []
    targets = []
    for inputs, y in make_dataset(data, split, config, seed):
        check_stop(root, deadline)
        probabilities.append(model(inputs, training=False).numpy())
        targets.append(y.numpy().astype(np.uint8))
    probabilities = np.concatenate(probabilities)
    targets = np.concatenate(targets)
    if probabilities.shape != targets.shape or not np.isfinite(probabilities).all():
        raise ValueError("Invalid predictions")
    frame = data["frames"][split]
    metrics = []
    for source in ["all", "audio", "soundscape"]:
        selected = (
            np.ones(len(frame), dtype=bool)
            if source == "all"
            else frame.source.eq(source).to_numpy()
        )
        if selected.any():
            metrics.append(evaluate_source(targets[selected], probabilities[selected], source))
    np.savez_compressed(
        Path(run_dir) / f"{split}_predictions.npz",
        sample_ids=frame.sample_id.to_numpy(dtype=str),
        recording_ids=frame.recording_id.to_numpy(dtype=str),
        sources=frame.source.to_numpy(dtype=str),
        class_names=np.asarray(data["classes"]),
        y_true=targets,
        y_probability=probabilities,
    )
    write_json(Path(run_dir) / f"{split}_metrics.json", metrics)
    species_rows = []
    for source in ["audio", "soundscape"]:
        selected = frame.source.eq(source).to_numpy()
        truth, scores = targets[selected], probabilities[selected]
        if not len(truth):
            continue
        for i, species in enumerate(data["classes"]):
            positives = int(truth[:, i].sum())
            precision, recall, f1, _ = precision_recall_fscore_support(
                truth[:, i], scores[:, i] >= THRESHOLD, average="binary", zero_division=0
            )
            species_rows.append(
                dict(
                    source=source,
                    species=species,
                    examples=len(truth),
                    positives=positives,
                    roc_auc=(
                        float(roc_auc_score(truth[:, i], scores[:, i]))
                        if 0 < positives < len(truth)
                        else None
                    ),
                    average_precision=(
                        float(average_precision_score(truth[:, i], scores[:, i]))
                        if positives
                        else None
                    ),
                    precision=float(precision),
                    recall=float(recall),
                    f1=float(f1),
                )
            )
    pd.DataFrame(species_rows).to_csv(Path(run_dir) / f"{split}_species_metrics.csv", index=False)
    return metrics


# %% 3.7 One complete experiment
def run_trial(index, config, seed, data, root, deadline, max_epochs=MAX_EPOCHS, patience=PATIENCE):
    root = Path(root)
    run_dir = root / "runs" / f"config_{index:02d}_seed{seed}"
    result_file = run_dir / "result.json"
    if result_file.exists():
        result = json.loads(result_file.read_text())
        assert result["config"] == config and result["split_hash"] == data["split_hash"]
        return result
    check_stop(root, deadline)
    write_json(root / "STATUS.json", dict(phase="training", job=run_dir.name, completed_epochs=0))
    started = time.monotonic()
    model, state = train_model(config, data, run_dir, seed, root, deadline, max_epochs, patience)
    metrics = evaluate_model(model, data, "val", config, seed, run_dir, root, deadline)
    result = dict(
        index=index,
        config=config,
        seed=seed,
        split_hash=data["split_hash"],
        actual_epochs=state["epoch"],
        best_epoch=int(np.argmin([r["val_loss"] for r in state["history"]])) + 1,
        metrics=metrics,
        score=next(m["macro_average_precision"] for m in metrics if m["source"] == "all"),
        last_session_seconds=time.monotonic() - started,
        test_used=False,
    )
    fig, ax = plt.subplots(figsize=(7, 4))
    h = pd.DataFrame(state["history"])
    ax.plot(np.arange(1, len(h) + 1), h.loss, label="Training (dropout enabled)")
    ax.plot(np.arange(1, len(h) + 1), h.val_loss, label="Validation")
    ax.set(xlabel="Epoch", ylabel="Binary cross-entropy", title=run_dir.name)
    ax.legend()
    fig.tight_layout()
    fig.savefig(run_dir / "learning_curve.png", dpi=150)
    plt.close(fig)
    write_json(result_file, result)
    del model
    gc.collect()
    return result


# %% 4.1 Search space and selection rules
def create_search_plan():
    rng = np.random.default_rng(SEARCH_SEED)
    configs = [BASELINE_CONFIG.copy()]
    while len(configs) < 12:
        config = dict(
            hidden_units=int(rng.choice([64, 128, 256])),
            learning_rate=float(10 ** rng.uniform(np.log10(0.0003), np.log10(0.003))),
            dropout=float(rng.choice([0, 0.2, 0.4])),
            batch_size=int(rng.choice([8, 16, 32])),
        )
        if config not in configs:
            configs.append(config)
    return dict(
        configs=configs,
        search_seed=SEARCH_SEED,
        split_seed=SPLIT_SEED,
        training_seeds=TRAINING_SEEDS,
        max_epochs=MAX_EPOCHS,
        patience=PATIENCE,
        checkpoint="minimum validation BCE",
        objective="mean validation macro AP",
        test_used=False,
    )


# %% 4.2 Search summaries and plots
def summarize_search(root):
    root = Path(root)
    results = [json.loads(p.read_text()) for p in (root / "runs").glob("*/result.json")]
    rows = []
    for r in results:
        all_metrics = next(m for m in r["metrics"] if m["source"] == "all")
        sc = next((m for m in r["metrics"] if m["source"] == "soundscape"), {})
        rows.append(
            dict(
                index=r["index"],
                seed=r["seed"],
                macro_ap=r["score"],
                macro_roc_auc=all_metrics["macro_roc_auc"],
                micro_f1=all_metrics["micro_f1"],
                soundscape_ap=sc.get("macro_average_precision"),
                best_epoch=r["best_epoch"],
                actual_epochs=r["actual_epochs"],
                **r["config"],
            )
        )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).sort_values(["seed", "index"])
    frame.to_csv(root / "leaderboard.csv", index=False)
    initial = frame[frame.seed.eq(42)]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(initial["index"], initial.macro_ap)
    ax.set(xlabel="Configuration", ylabel="Validation macro AP", title="Random search results")
    fig.tight_layout()
    fig.savefig(root / "search_results.png", dpi=150)
    plt.close(fig)
    return frame


# %% 4.3 Resumable random search and seed confirmation
def run_search(data, root, hours=3):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + hours * 3600
    plan = create_search_plan()
    plan["split_hash"] = data["split_hash"]
    if (root / "plan.json").exists():
        if json.loads((root / "plan.json").read_text()) != plan:
            raise ValueError("Search plan changed; use a new directory")
    else:
        write_json(root / "plan.json", plan)
    failed = []

    def attempt(index, seed):
        try:
            return run_trial(index, plan["configs"][index], seed, data, root, deadline)
        except InterruptedError:
            raise
        except Exception:
            failed.append(dict(index=index, seed=seed))
            (root / f"error_{index:02d}_seed{seed}.txt").write_text(traceback.format_exc())
            return None
        finally:
            summarize_search(root)

    try:
        initial = [attempt(i, 42) for i in range(len(plan["configs"]))]
        if any(r is None for r in initial):
            write_json(root / "STATUS.json", dict(phase="incomplete_errors", failed=failed))
            return
        ranked = sorted(
            [r for r in initial if r["index"] != 0], key=lambda r: (-r["score"], r["index"])
        )
        selected = [0] + [r["index"] for r in ranked[:2]]
        write_json(root / "selected.json", selected)
        for seed in [43, 44]:
            for i in selected:
                attempt(i, seed)
        frame = summarize_search(root)
        if failed:
            write_json(root / "STATUS.json", dict(phase="incomplete_errors", failed=failed))
            return
        confirmation = (
            frame[frame["index"].isin(selected)]
            .groupby("index")
            .macro_ap.agg(["mean", "std", "count"])
            .reset_index()
        )
        assert confirmation["count"].eq(3).all()
        confirmation = confirmation.sort_values(["mean", "index"], ascending=[False, True])
        confirmation.to_csv(root / "seed_comparison.csv", index=False)
        winner = int(confirmation.iloc[0]["index"])
        write_json(
            root / "selection.json",
            dict(
                index=winner,
                config=plan["configs"][winner],
                deployment_seed=42,
                mean_macro_ap=float(confirmation.iloc[0]["mean"]),
                std_macro_ap=float(confirmation.iloc[0]["std"]),
                criterion="highest mean validation macro AP over seeds 42,43,44; tie: lower configuration index",
                test_used=False,
            ),
        )
        write_json(
            root / "STATUS.json",
            dict(phase="complete", completed_jobs=len(frame), winner=winner, test_used=False),
        )
    except InterruptedError as exc:
        frame = summarize_search(root)
        write_json(
            root / "STATUS.json", dict(phase="paused", reason=str(exc), completed_jobs=len(frame))
        )


# %% 5.1 Evaluation setup
def freeze_evaluation_setup(data, root):
    """Record the validation-selected configuration and immutable checkpoint hashes."""
    root = Path(root)
    selection = json.loads((root / "selection.json").read_text())
    plan = json.loads((root / "plan.json").read_text())
    if json.loads((root / "STATUS.json").read_text())["phase"] != "complete":
        raise ValueError("Complete hyperparameter selection before final evaluation.")
    if plan["split_hash"] != data["split_hash"]:
        raise ValueError("The evaluation split differs from the search split.")
    winner = selection["index"]
    if selection["config"] != plan["configs"][winner] or selection["deployment_seed"] != 42:
        raise ValueError("The selected configuration or deployment seed changed.")
    output = root / "final_evaluation"
    output.mkdir(exist_ok=True)
    models = []
    for index in sorted(set([0, winner])):
        run = root / "runs" / f"config_{index:02d}_seed42"
        config = plan["configs"][index]
        record = json.loads((run / "result.json").read_text())
        if (
            record["config"] != config
            or record["split_hash"] != data["split_hash"]
            or record["seed"] != 42
        ):
            raise ValueError("Checkpoint provenance does not match the fixed search.")
        checkpoint = run / "best_model.keras"
        models.append(
            dict(
                index=index,
                model="Baseline" if index == 0 else "Optimized",
                config=config,
                checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
        )
    setup = dict(
        models=models,
        split_hash=data["split_hash"],
        training_seed=42,
        threshold=THRESHOLD,
        selection_sha256=hashlib.sha256((root / "selection.json").read_bytes()).hexdigest(),
        selection_criterion=selection["criterion"],
        test_used_for_selection=False,
    )
    path = output / "frozen_setup.json"
    if path.exists() and json.loads(path.read_text()) != setup:
        raise ValueError("The frozen comparison changed. Do not silently overwrite it.")
    write_json(path, setup)
    return setup


# %% 5.2 Split verification and class coverage
def audit_evaluation_split(data, root):
    """Verify row, recording and metadata-group separation without viewing predictions."""
    root = Path(root)
    output = root / "final_evaluation"
    output.mkdir(exist_ok=True)
    frames = data["frames"]
    overlaps = []
    for split, frame in frames.items():
        if frame.empty or not frame.sample_id.is_unique:
            raise ValueError(f"Empty split or repeated sample identifiers: {split}")
    for left, right in [("train", "val"), ("train", "test"), ("val", "test")]:
        for column in ["sample_id", "recording_id", "audit_group"]:
            count = len(set(frames[left][column]) & set(frames[right][column]))
            overlaps.append(dict(left=left, right=right, identifier=column, overlap=count))
            if count:
                raise ValueError(f"Overlap between {left} and {right}: {column}")
    manifest = pd.read_csv(data["feature_dir"] / "manifest.csv", keep_default_na=False)
    expected_test = set(manifest.loc[manifest.split.eq("test"), "sample_id"])
    if set(frames["test"].sample_id) != expected_test:
        raise ValueError("Test examples differ from the original reserved test set.")
    excluded = pd.read_csv(root / "excluded_test_connected.csv", keep_default_na=False)
    if set(excluded.audit_group) & (
        set(frames["train"].audit_group) | set(frames["val"].audit_group)
    ):
        raise ValueError("A test-connected group entered model development.")
    # Determine metric eligibility from labels, using the same class order for both models.
    class_index = {name: i for i, name in enumerate(data["classes"])}
    summary, coverage = [], []
    for split, frame in frames.items():
        truth = np.zeros((len(frame), len(class_index)), dtype=np.uint8)
        for row_index, row in enumerate(frame.itertuples()):
            for label in set(json.loads(row.primary_labels)) | set(
                json.loads(row.secondary_labels)
            ):
                truth[row_index, class_index[label]] = 1
        for source in ["all", "audio", "soundscape"]:
            mask = (
                np.ones(len(frame), dtype=bool)
                if source == "all"
                else frame.source.eq(source).to_numpy()
            )
            subset = frame.loc[mask]
            if subset.empty:
                continue
            support = truth[mask].sum(axis=0)
            summary.append(
                dict(
                    split=split,
                    source=source,
                    examples=len(subset),
                    recordings=subset.recording_id.nunique(),
                    groups=subset.audit_group.nunique(),
                    windows=int(subset.n_windows.sum()),
                    ap_eligible_classes=int((support > 0).sum()),
                    auc_eligible_classes=int(((support > 0) & (support < len(subset))).sum()),
                )
            )
            for i, name in enumerate(data["classes"]):
                coverage.append(
                    dict(
                        split=split,
                        source=source,
                        species=name,
                        positives=int(support[i]),
                        examples=len(subset),
                    )
                )
    pd.DataFrame(summary).to_csv(output / "split_coverage.csv", index=False)
    pd.DataFrame(coverage).to_csv(output / "class_coverage.csv", index=False)
    audit = dict(
        passed=True,
        overlaps=overlaps,
        original_test_rows_preserved=True,
        excluded_buffer_examples=int((~excluded.sample_id.isin(expected_test)).sum()),
        scope="Held out from this hyperparameter search; metadata-group separation is not a guarantee of geographic independence or historical non-use.",
    )
    write_json(output / "split_audit.json", audit)
    return pd.DataFrame(summary)


# %% 5.3 Predictions and metrics
def evaluate_frozen_models(data, root, setup, hours=1):
    """Evaluate saved weights, without training or changing the selected parameters."""
    root = Path(root)
    output = root / "final_evaluation"
    deadline = time.monotonic() + hours * 3600
    rows = []
    for entry in setup["models"]:
        index, config = entry["index"], entry["config"]
        checkpoint = root / "runs" / f"config_{index:02d}_seed42" / "best_model.keras"
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != entry["checkpoint_sha256"]:
            raise ValueError("Frozen checkpoint changed.")
        tf.keras.backend.clear_session()
        model = tf.keras.models.load_model(checkpoint, compile=False)
        dest = output / f"config_{index:02d}"
        dest.mkdir(exist_ok=True)
        for split in ["train", "val", "test"]:
            check_stop(root, deadline)
            marker = dest / f"{split}_complete.json"
            files = [
                dest / f"{split}_{name}"
                for name in ["metrics.json", "predictions.npz", "species_metrics.csv"]
            ]
            provenance = dict(
                checkpoint=entry["checkpoint_sha256"],
                split_hash=data["split_hash"],
                threshold=THRESHOLD,
            )
            write_json(
                output / "STATUS.json", dict(phase="evaluating", model=entry["model"], split=split)
            )
            if marker.exists() and all(path.exists() for path in files):
                if json.loads(marker.read_text()) != provenance:
                    raise ValueError("Cached evaluation provenance changed.")
                metrics = json.loads(files[0].read_text())
            else:
                metrics = evaluate_model(model, data, split, config, 42, dest, root, deadline)
                write_json(marker, provenance)
            for metric in metrics:
                rows.append(dict(index=index, model=entry["model"], split=split, **metric))
            print(f"Evaluated {entry['model']}: {split}", flush=True)
        del model
        gc.collect()
    table = pd.DataFrame(rows)
    table.to_csv(output / "comparison.csv", index=False)
    write_json(output / "comparison.json", rows)
    return table


# %% 5.4 Model comparison
def plot_final_comparison(table, root, setup):
    """Plot the fixed comparison; species plots are descriptive, not selection rules."""
    output = Path(root) / "final_evaluation"
    order = [entry["model"] for entry in setup["models"]]

    def bar_plot(frame, category, categories, title, filename):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        positions = np.arange(len(categories))
        width = 0.7 / len(order)
        for j, model_name in enumerate(order):
            values = (
                frame[frame.model.eq(model_name)]
                .set_index(category)
                .reindex(categories)
                .macro_average_precision.to_numpy()
            )
            bars = ax.bar(
                positions + (j - (len(order) - 1) / 2) * width, values, width, label=model_name
            )
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set(
            xticks=positions,
            xticklabels=categories,
            ylim=(0, 1.08),
            ylabel="Macro average precision",
            title=title,
        )
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)

    bar_plot(
        table[table.source.eq("all")],
        "split",
        ["train", "val", "test"],
        "Baseline and optimized model: split-level performance",
        "split_macro_ap.png",
    )
    bar_plot(
        table[table.split.eq("test") & table.source.ne("all")],
        "source",
        ["audio", "soundscape"],
        "Test performance by recording source",
        "test_source_macro_ap.png",
    )
    if len(setup["models"]) == 2:
        baseline = pd.read_csv(
            output / "config_00" / "test_species_metrics.csv", dtype={"species": str}
        )
        winner = next(entry["index"] for entry in setup["models"] if entry["index"] != 0)
        optimized = pd.read_csv(
            output / f"config_{winner:02d}" / "test_species_metrics.csv", dtype={"species": str}
        )
        species = baseline.merge(
            optimized,
            on=["source", "species"],
            suffixes=("_baseline", "_optimized"),
            validate="one_to_one",
        )
        if not (species.positives_baseline == species.positives_optimized).all():
            raise ValueError("Species supports differ between models.")
        species["ap_difference"] = (
            species.average_precision_optimized - species.average_precision_baseline
        )
        species.to_csv(output / "test_species_comparison.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
        for ax, source in zip(axes, ["audio", "soundscape"]):
            subset = species[species.source.eq(source) & species.positives_baseline.gt(0)]
            for low, color, label in [
                (False, "#2166ac", "At least 5 positives"),
                (True, "#e69528", "1–4 positives"),
            ]:
                selected = subset.positives_baseline.lt(5) == low
                ax.scatter(
                    subset.loc[selected, "average_precision_baseline"],
                    subset.loc[selected, "average_precision_optimized"],
                    s=26,
                    alpha=0.7,
                    color=color,
                    label=label,
                )
            ax.plot([0, 1], [0, 1], "--", color="gray", linewidth=1)
            ax.set(
                title=f"{source}: {len(subset)} eligible species",
                xlabel="Baseline AP",
                xlim=(-0.03, 1.03),
                ylim=(-0.03, 1.03),
            )
            ax.legend(fontsize=8, loc="lower right")
        axes[0].set_ylabel("Optimized AP")
        fig.suptitle(
            "Test species comparison (descriptive; positive counts are not independent recordings)"
        )
        fig.tight_layout()
        fig.savefig(output / "test_species_ap.png", dpi=160)
        plt.close(fig)


# %% 5.5 Save and display final results
def final_evaluation(data, root, test_audit_confirmed=False, hours=1):
    """Run the frozen protocol after selection; completed splits can be reused."""
    if not test_audit_confirmed:
        raise ValueError("Review the evaluation protocol before enabling the final test.")
    root = Path(root)
    setup = freeze_evaluation_setup(data, root)
    coverage = audit_evaluation_split(data, root)
    try:
        table = evaluate_frozen_models(data, root, setup, hours=hours)
        plot_final_comparison(table, root, setup)
        # Confirm evaluation did not modify the selection or the model artifacts.
        assert setup == freeze_evaluation_setup(data, root)
        write_json(
            root / "final_evaluation" / "STATUS.json",
            dict(
                phase="complete",
                models=len(setup["models"]),
                metric_rows=len(table),
                test_used_for_selection=False,
                checkpoints_unchanged=True,
            ),
        )
        return table
    except InterruptedError as exc:
        write_json(root / "final_evaluation" / "STATUS.json", dict(phase="paused", reason=str(exc)))
        raise
