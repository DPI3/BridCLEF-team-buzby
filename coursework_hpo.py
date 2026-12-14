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
import shutil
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

# All training weights are equal in the reference model.
BASELINE_CONFIG = dict(
    hidden_units=128, hidden_layers=1, activation="relu", normalization="none",
    dropout=0.2, pooling="attention", batch_size=8, learning_rate=0.001,
    optimizer="adam", weight_decay=0.0, lr_schedule="constant", clipnorm=1.0,
    soundscape_weight=1.0, secondary_weight=1.0, rating_ratio=1.0,
    class_balance_power=0.0, loss="bce", negative_gamma=0.0, negative_margin=0.0,
)
SPLIT_SEED = 42
SEARCH_SEED = 20261212
TRAINING_SEEDS = [42, 43, 44]
MAX_EPOCHS = 20
PATIENCE = 4
MIN_EPOCHS = 4
TIME_LIMIT_HOURS = 6  # Hours per stage invocation. Set to None for no notebook time limit.
THRESHOLD = 0.5
RUNG_EPOCHS = [4, 8, 16]
PROTOCOL = "balanced_attention_mil_hpo_v1"
SPLITS = ("train", "val", "test")
SOURCES = ("audio", "soundscape")
BUCKET_BOUNDARIES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
MAX_PADDED_WINDOWS = 2048  # Long bags use smaller batches; no windows are discarded.
EVAL_BATCH_SIZE = 64


def write_json(path, value):
    """Publish complete state records atomically."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    temporary.replace(path)


def read_json(path):
    """Load a saved run configuration or progress record from UTF-8 JSON."""
    return json.loads(Path(path).read_text(encoding="utf8"))


def configure_tensorflow():
    """Request deterministic operations and enable GPU memory growth where available."""
    tf.config.experimental.enable_op_determinism()
    for gpu in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(gpu, True)
        except RuntimeError:
            pass


# %% 3.2 Fixed data and split
def prepare_data(feature_dir, output_dir):
    """Load the single Section 10 assignment; never split data inside a trial."""
    feature_dir, output_dir = map(Path, (feature_dir, output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    classes = read_json(feature_dir / "class_names.json")
    feature_config = read_json(feature_dir / "config.json")
    if feature_config.get("representation") != "perch_v2_frozen_embeddings" or feature_config.get(
        "shape_per_window"
    ) != [1536]:
        raise ValueError("Run the frozen Perch export in Part 2 first.")
    if len(set(classes)) != len(classes):
        raise ValueError("Duplicate class identifiers.")
    split_policy = read_json(feature_dir / "splits" / "split_config.json")
    if (split_policy.get("group_policy") != "recording and identical cached Perch features only"
            or "coverage_repair" not in split_policy):
        raise ValueError("Run the current Section 10 recording/feature split first.")
    manifest = pd.read_csv(feature_dir / "manifest.csv", keep_default_na=False)
    required = {"sample_id", "recording_id", "audit_group", "split", "source", "rating",
                "primary_labels", "secondary_labels", "feature_file", "n_windows"}
    if required - set(manifest) or manifest.empty or not manifest.sample_id.is_unique:
        raise ValueError("Missing manifest fields or duplicate bags.")
    if set(manifest.split) != set(SPLITS) or not manifest.source.isin(SOURCES).all():
        raise ValueError("Invalid split or source names.")
    if (manifest.n_windows.astype(int) <= 0).any():
        raise ValueError("A bag is empty.")
    hashes = pd.read_csv(feature_dir / "splits" / "feature_hashes.csv", dtype=str)
    if not hashes.sample_id.is_unique or set(hashes.sample_id) != set(manifest.sample_id):
        raise ValueError("The Perch hash table does not match the exported bags.")
    merged = manifest.merge(hashes, on="sample_id", validate="one_to_one")
    for column in ("recording_id", "audit_group", "feature_sha256"):
        if merged.groupby(column).split.nunique().gt(1).any():
            raise ValueError(f"{column} crosses splits.")
    frames = {name: manifest.loc[manifest.split.eq(name)].sort_values("sample_id")
              .reset_index(drop=True) for name in SPLITS}
    for split, frame in frames.items():
        saved = pd.read_csv(feature_dir / "splits" / f"{split}.csv", keep_default_na=False)
        if set(frame.sample_id) != set(saved.sample_id):
            raise ValueError(f"Section 10 manifest differs for {split}.")
        if split_policy.get("full_export") and set(frame.source) != set(SOURCES):
            raise ValueError(f"Full {split} is missing a recording source.")
    # Bind each trial to the actual examples, feature hashes, class order
    # and export settings. Matching split sizes alone cannot establish identity.
    digest = hashlib.sha256()
    for split in SPLITS:
        digest.update(frames[split].to_csv(index=False).encode())
    digest.update(hashes.sort_values("sample_id").to_csv(index=False).encode())
    digest.update(json.dumps([classes, feature_config, split_policy], sort_keys=True).encode())
    digest = digest.hexdigest()
    hash_file = output_dir / "split_hash.txt"
    if hash_file.exists() and hash_file.read_text().strip() != digest:
        raise ValueError("The data or split changed; use a new HPO directory.")
    hash_file.write_text(digest, encoding="utf8")
    for split, frame in frames.items():
        frame.to_csv(output_dir / f"{split}_manifest.csv", index=False)
    write_json(output_dir / "split_summary.json", dict(
        seed=SPLIT_SEED, counts={s: len(f) for s, f in frames.items()},
        windows={s: int(f.n_windows.sum()) for s, f in frames.items()},
        all_exported_bags_assigned=True, split_policy=split_policy,
        limitation="Whole recordings and exact feature copies are grouped; geographic independence is not guaranteed.",
    ))
    write_json(output_dir / "class_names.json", classes)
    write_json(output_dir / "feature_config.json", feature_config)
    write_json(output_dir / "environment.json", dict(
        python=platform.python_version(), packages={name: importlib.metadata.version(name) for name in
            ("tensorflow", "keras", "numpy", "pandas", "scikit-learn", "matplotlib")},
        gpu_devices=[device.name for device in tf.config.list_physical_devices("GPU")],
    ))
    return dict(feature_dir=feature_dir, classes=classes, frames=frames, split_hash=digest,
                feature_hashes=dict(zip(hashes.sample_id, hashes.feature_sha256)),
                full_export=bool(split_policy.get("full_export")))


def audit_evaluation_split(data, root, output=None):
    """Audit the labels and groups independently of trained predictions."""
    root = Path(root)
    output = Path(output) if output is not None else root / "data_audit"
    output.mkdir(parents=True, exist_ok=True)
    frames = data["frames"]
    overlaps = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        a, b = frames[left], frames[right]
        row = {column:len(set(a[column]) & set(b[column])) for column in
               ("sample_id", "recording_id", "audit_group")}
        ha = {data["feature_hashes"][sample] for sample in a.sample_id}
        hb = {data["feature_hashes"][sample] for sample in b.sample_id}
        row["feature_sha256"] = len(ha & hb)
        overlaps[f"{left}_{right}"] = row
        if any(row.values()):
            raise ValueError(f"Split overlap: {left}, {right}: {row}")
    all_saved = pd.read_csv(data["feature_dir"] / "manifest.csv", keep_default_na=False)
    all_used = pd.concat(list(frames.values()), ignore_index=True)
    if not all_used.sample_id.is_unique or set(all_used.sample_id) != set(all_saved.sample_id):
        raise ValueError("Final split lost or duplicated prepared bags.")
    summary, class_rows = [], []
    for split, frame in frames.items():
        primary, secondary, truth = make_targets(frame, data["classes"])
        for source in ("all", *SOURCES):
            mask = np.ones(len(frame), dtype=bool) if source == "all" else frame.source.eq(source).to_numpy()
            if not mask.any():
                continue
            subset = frame.loc[mask]
            target = truth[mask]
            positives = target.sum(axis=0)
            group_ids = subset.audit_group.to_numpy()
            summary.append(dict(split=split, source=source, examples=len(subset),
                recordings=int(subset.recording_id.nunique()), groups=int(subset.audit_group.nunique()),
                windows=int(subset.n_windows.sum()), ap_eligible_classes=int((positives>0).sum()),
                auc_eligible_classes=int(((positives>0)&(positives<len(subset))).sum())))
            for i, name in enumerate(data["classes"]):
                class_rows.append(dict(split=split, source=source, species=name, examples=len(subset),
                    positives=int(positives[i]), primary_positives=int(primary[mask,i].sum()),
                    secondary_only_positives=int(((secondary[mask,i]>0)&(primary[mask,i]==0)).sum()),
                    positive_groups=int(np.unique(group_ids[target[:,i]>0]).size)))
    summary = pd.DataFrame(summary)
    summary.to_csv(output / "split_coverage.csv", index=False)
    pd.DataFrame(class_rows).to_csv(output / "class_coverage.csv", index=False)
    represented = np.maximum.reduce([make_targets(frame,data["classes"])[2].max(axis=0) for frame in frames.values()])
    train = make_targets(frames["train"], data["classes"])[2].max(axis=0)
    if not np.array_equal(represented, train):
        raise ValueError("Training lacks some represented species.")
    write_json(output / "split_audit.json", dict(passed=True, overlaps=overlaps,
        all_exported_bags_assigned=True, training_class_coverage=int(train.sum()),
        fixed_test_rows_preserved=True, scope="Recording and exact-feature isolation, not geographic independence."))
    return summary


# %% 3.3 Packed embeddings, label weights and length-bucketed batches
def make_targets(frame, classes):
    """Keep primary and secondary labels separate until computing training weights."""
    index = {name: i for i, name in enumerate(classes)}
    primary = np.zeros((len(frame), len(classes)), dtype=np.uint8)
    secondary = np.zeros_like(primary)
    for i, row in enumerate(frame.itertuples()):
        for labels, target in ((row.primary_labels, primary), (row.secondary_labels, secondary)):
            target[i, [index[label] for label in json.loads(labels)]] = 1
    return primary, secondary, np.maximum(primary, secondary)


def read_example(row, data, primary, secondary):
    """Verify the original saved embeddings and hard labels once during packing."""
    path = (data["feature_dir"] / row.feature_file).resolve()
    if path.parent != data["feature_dir"].resolve():
        raise ValueError("Unexpected feature path.")
    with np.load(path, allow_pickle=False) as saved:
        if (saved["sample_id"].item() != row.sample_id
                or saved["recording_id"].item() != row.recording_id):
            raise ValueError(f"Saved identifiers differ: {row.sample_id}")
        features = saved["features"]
        if not np.array_equal(saved["primary_target"], primary) or not np.array_equal(
            saved["secondary_target"], secondary
        ):
            raise ValueError(f"Saved targets differ: {row.sample_id}")
    if features.shape != (int(row.n_windows), 1536) or not np.isfinite(features).all():
        raise ValueError(f"Invalid embedding: {row.sample_id}")
    digest = hashlib.sha256()
    digest.update(np.asarray(features.shape, dtype=np.int64).tobytes())
    digest.update(features.tobytes())
    if digest.hexdigest() != data["feature_hashes"][row.sample_id]:
        raise ValueError(f"Embedding content changed: {row.sample_id}")
    return features.astype(np.float32, copy=False)


def prepare_packed(data, root, cache_dir=None, deadline=None):
    """Pack embeddings into float32 memory-mapped arrays; preserve every bag.

    Each completed block is flushed before updating the cursor. It is safe to
    repeat the last uncommitted block after an interruption.
    """
    root = Path(root)
    cache_dir = Path(cache_dir) if cache_dir is not None else root / "packed_embeddings"
    cache_dir.mkdir(parents=True, exist_ok=True)
    deadline = float("inf") if deadline is None else deadline
    packed = {}
    for split, frame in data["frames"].items():
        check_stop(root, deadline)
        primary, secondary, truth = make_targets(frame, data["classes"])
        lengths = frame.n_windows.to_numpy(dtype=np.int64)
        # Bag i occupies rows offsets[i] through offsets[i+1] - 1. Storing only
        # real windows avoids padding the entire dataset to its longest clip.
        offsets = np.concatenate(([0], np.cumsum(lengths)))
        identity = dict(protocol=PROTOCOL, split_hash=data["split_hash"], split=split,
                        examples=len(frame), windows=int(offsets[-1]), dtype="float32")
        final = cache_dir / f"{split}_features.npy"
        partial = cache_dir / f"{split}_features.partial.npy"
        marker = cache_dir / f"{split}_complete.json"
        cursor = cache_dir / f"{split}_progress.json"
        shape = (int(offsets[-1]), 1536)
        if marker.exists():
            if read_json(marker) != identity or not final.exists():
                raise ValueError(f"Packed {split} belongs to another split or is missing.")
        else:
            state = read_json(cursor) if cursor.exists() else dict(identity=identity, rows=0)
            if state["identity"] != identity or not 0 <= int(state["rows"]) <= len(frame):
                raise ValueError(f"Packed {split} cursor belongs to another split.")
            start = int(state["rows"])
            if final.exists() and start == len(frame):
                write_json(marker, identity)  # Recovered after the final rename.
            else:
                if start and not partial.exists():
                    raise ValueError(f"Missing partial {split} embedding array.")
                if final.exists():
                    raise ValueError(f"Unexpected unmapped {split} cache; use a new cache directory.")
                mmap = np.lib.format.open_memmap(partial, mode="r+" if start else "w+",
                                                 dtype=np.float32, shape=shape)
                if mmap.shape != shape or mmap.dtype != np.float32:
                    raise ValueError(f"Invalid packed {split} shape or type.")
                write_json(cursor, state)
                try:
                    rows = list(frame.itertuples(index=False))
                    for i in range(start, len(frame)):
                        if i % 256 == 0:
                            check_stop(root, deadline)
                        mmap[offsets[i]:offsets[i+1]] = read_example(rows[i], data, primary[i], secondary[i])
                        if (i+1) % 512 == 0 or i+1 == len(frame):
                            # Flush features before advancing the cursor. A restart can safely
                            # rewrite rows written after the last recorded position.
                            mmap.flush()
                            write_json(cursor, dict(identity=identity, rows=i+1))
                            write_json(root / "STATUS.json", dict(phase="packing", split=split,
                                                                  completed_bags=i+1, total_bags=len(frame)))
                finally:
                    del mmap
                partial.replace(final)
                write_json(marker, identity)
        features = np.load(final, mmap_mode="r", allow_pickle=False)
        if features.shape != shape or features.dtype != np.float32:
            raise ValueError(f"Invalid completed embedding array for {split}.")
        packed[split] = dict(features=features, offsets=offsets, lengths=lengths,
                             primary=primary, secondary=secondary, truth=truth,
                             soundscape=frame.source.eq("soundscape").to_numpy(),
                             rating=pd.to_numeric(frame.rating, errors="coerce").to_numpy(dtype=np.float32))
        print(f"Packed {split}: {len(frame):,} bags, {shape[0]:,} windows", flush=True)
    data["packed"] = packed
    write_json(root / "packed_cache.json", dict(cache_dir=str(cache_dir), split_hash=data["split_hash"],
                                                dtype="float32", all_bags_preserved=True))
    return data


def loss_weights(arrays, config):
    """Compute source, rating and class weights exclusively from training examples."""
    source = np.where(arrays["soundscape"], config["soundscape_weight"], 1.0)
    rating = np.ones(len(source), dtype=np.float64)
    valid = (~arrays["soundscape"]) & np.isfinite(arrays["rating"]) & (arrays["rating"] > 0)
    # Ratio = the relative weight of rating 5 versus rating 0.5. Zero is neutral.
    quality = (np.clip(arrays["rating"][valid], 0.5, 5.0) - 0.5) / 4.5
    rating[valid] = config["rating_ratio"] ** (quality - 0.5)
    bag_weights = source * rating
    bag_weights /= bag_weights.mean()  # Avoid a separate change to the loss scale.
    # Count positive training bags per species. The median sets a typical
    # frequency and clipping limits the influence of very rare labels.
    positive_counts = arrays["truth"].sum(axis=0).astype(np.float64)
    reference = np.median(positive_counts[positive_counts > 0])
    class_weights = np.clip((reference / np.maximum(positive_counts, 1)) **
                            config["class_balance_power"], 0.25, 8.0)
    return bag_weights.astype(np.float32), class_weights.astype(np.float32)


def batch_indices(lengths, batch_size, seed, epoch=0, shuffle=False):
    """Shuffle within length buckets, then shuffle complete batches per epoch."""
    # Derive the order from the epoch as well as the seed so a resumed
    # epoch can reproduce its batches without replaying earlier epochs.
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch, 8731]))
    bucket_ids = np.searchsorted(BUCKET_BOUNDARIES, lengths, side="left")
    batches = []
    for bucket in np.unique(bucket_ids):
        indices = np.flatnonzero(bucket_ids == bucket)
        if shuffle:
            indices = rng.permutation(indices)
        else:
            indices = indices[np.argsort(lengths[indices], kind="stable")]
        # Size each batch for its longest possible bag. A very long recording
        # can still be processed on its own without dropping windows.
        capacity = min(batch_size, max(1, MAX_PADDED_WINDOWS // int(lengths[indices].max())))
        batches.extend(indices[i:i+capacity] for i in range(0, len(indices), capacity))
    if shuffle:
        batches = [batches[i] for i in rng.permutation(len(batches))]
    return batches


def make_dataset(data, split, config, seed, epoch=0, training=False):
    """Read one padded batch from the packed array; retain indices for evaluation."""
    a = data["packed"][split]
    count = len(data["classes"])
    batches = batch_indices(a["lengths"], config["batch_size"] if training else EVAL_BATCH_SIZE,
                            seed, epoch, shuffle=training)
    if training:
        w_bag, w_class = loss_weights(a, config)

    def generator():
        for indices in batches:
            length = int(a["lengths"][indices].max())
            features = np.zeros((len(indices), length, 1536), dtype=np.float32)
            mask = np.zeros((len(indices), length), dtype=bool)
            for j, index in enumerate(indices):
                start, stop = a["offsets"][index:index+2]
                features[j, :stop-start] = a["features"][start:stop]
                mask[j, :stop-start] = True
            inputs = {"features": features, "mask": mask}
            truth = a["truth"][indices].astype(np.float32)
            if training:
                # If a species is both primary and secondary, primary wins.
                positive = np.where(a["primary"][indices] > 0, 1.0, config["secondary_weight"])
                positive = (positive * w_class[None, :]).astype(np.float32)
                # Pack binary targets and positive weights side by side for the loss.
                # Keras applies the separate bag weight to the entire example.
                yield inputs, np.concatenate([truth, positive], axis=1), w_bag[indices]
            else:
                yield inputs, truth, indices.astype(np.int64)

    spec = {"features": tf.TensorSpec((None, None, 1536), tf.float32),
            "mask": tf.TensorSpec((None, None), tf.bool)}
    if training:
        signature = (spec, tf.TensorSpec((None, 2*count), tf.float32), tf.TensorSpec((None,), tf.float32))
    else:
        signature = (spec, tf.TensorSpec((None, count), tf.float32), tf.TensorSpec((None,), tf.int64))
    dataset = tf.data.Dataset.from_generator(generator, output_signature=signature)
    dataset = dataset.apply(tf.data.experimental.assert_cardinality(len(batches)))
    options = tf.data.Options()
    options.deterministic = True
    options.threading.private_threadpool_size = 2
    options.threading.max_intra_op_parallelism = 1
    return dataset.with_options(options).prefetch(1)


# %% 3.4 Attention MIL architecture and weighted loss
@tf.keras.utils.register_keras_serializable(package="BirdCLEF")
class MaskedAttentionPooling(tf.keras.layers.Layer):
    """Combine the real window probabilities separately for each species."""

    def __init__(self, mode="attention", **kwargs):
        super().__init__(**kwargs)
        if mode not in ("attention", "max", "attention_max"):
            raise ValueError(f"Unknown pooling: {mode}")
        self.mode = mode

    def call(self, inputs):
        scores, logits, mask = inputs
        # Broadcast one validity mask across species. Padding must contribute
        # neither probability mass in softmax nor a candidate maximum.
        mask = mask[..., None]
        if self.mode == "max":
            return tf.reduce_max(tf.where(mask, scores, tf.zeros_like(scores)), axis=1)
        # Normalize over time for each species separately. With one valid
        # window its weight is one, so that bag supplies no gradient to the
        # attention logits. The score head still learns from its label.
        masked_logits = tf.where(mask, logits, tf.cast(-1e9, logits.dtype))
        weights = tf.nn.softmax(masked_logits, axis=1)
        weights = tf.where(mask, weights, tf.zeros_like(weights))
        attention = tf.reduce_sum(weights * scores, axis=1)
        if self.mode == "attention_max":
            maximum = tf.reduce_max(tf.where(mask, scores, tf.zeros_like(scores)), axis=1)
            return 0.5 * (attention + maximum)
        return attention

    def get_config(self):
        return {**super().get_config(), "mode": self.mode}


@tf.keras.utils.register_keras_serializable(package="BirdCLEF")
class WeightedMultiLabelLoss(tf.keras.losses.Loss):
    """Hard binary targets plus positive-only label/class weights.

    The optional asymmetric variant keeps the positive BCE and downweights
    easy negatives. Sample weights are applied by Keras to the per-bag loss.
    """

    def __init__(self, loss_type="bce", negative_gamma=0.0, negative_margin=0.0, **kwargs):
        super().__init__(**kwargs)
        self.loss_type = loss_type
        self.negative_gamma = float(negative_gamma)
        self.negative_margin = float(negative_margin)

    def call(self, y_true, y_pred):
        # The loader stores hard labels in the first half and positive-only
        # multipliers in the second. Clip probabilities before taking logs.
        target, positive_weight = tf.split(tf.cast(y_true, tf.float32), 2, axis=-1)
        p = tf.clip_by_value(tf.cast(y_pred, tf.float32), 1e-7, 1-1e-7)
        positive = -positive_weight * tf.math.log(p)
        if self.loss_type == "asymmetric":
            # Negatives at or below the margin incur zero loss. Above it, the
            # focusing factor gives hard false positives more weight than easy ones.
            shifted = tf.maximum(p-self.negative_margin, 0.0)
            factor = tf.pow(shifted, self.negative_gamma) if self.negative_gamma else tf.ones_like(shifted)
            negative = -factor * tf.math.log1p(-shifted)
        else:
            negative = -tf.math.log1p(-p)
        # Average over species, leaving one loss per bag for Keras to weight.
        return tf.reduce_mean(target*positive + (1-target)*negative, axis=-1)

    def get_config(self):
        return {**super().get_config(), "loss_type": self.loss_type,
                "negative_gamma": self.negative_gamma, "negative_margin": self.negative_margin}


def build_model(config, n_classes, seed):
    """The same trainable MLP is applied to every real Perch window."""
    tf.keras.utils.set_random_seed(seed)
    features = tf.keras.Input(shape=(None, 1536), name="features")
    mask = tf.keras.Input(shape=(None,), dtype=tf.bool, name="mask")
    hidden = features
    for i in range(config["hidden_layers"]):
        hidden = tf.keras.layers.Dense(config["hidden_units"], name=f"window_dense_{i+1}")(hidden)
        if config["normalization"] == "layer":
            hidden = tf.keras.layers.LayerNormalization(name=f"window_norm_{i+1}")(hidden)
        if config["activation"] == "leaky_relu":
            hidden = tf.keras.layers.LeakyReLU(negative_slope=0.1, name=f"activation_{i+1}")(hidden)
        else:
            hidden = tf.keras.layers.Activation(config["activation"], name=f"activation_{i+1}")(hidden)
        hidden = tf.keras.layers.Dropout(config["dropout"], seed=seed+i+1, name=f"dropout_{i+1}")(hidden)
    # Independent sigmoids allow overlapping calls. The attention head
    # learns which windows matter for each species within a recording.
    scores = tf.keras.layers.Dense(n_classes, activation="sigmoid", dtype="float32", name="window_scores")(hidden)
    logits = (tf.keras.layers.Dense(n_classes, dtype="float32", name="attention_logits")(hidden)
              if config["pooling"] != "max" else scores)
    pooled = MaskedAttentionPooling(mode=config["pooling"], name="bag_pooling")([scores, logits, mask])
    return tf.keras.Model({"features": features, "mask": mask}, pooled, name="perch_attention_mil")


def compiled_model(config, n_classes, seed):
    """Pair the window classifier with the optimizer and loss specified by this trial."""
    model = build_model(config, n_classes, seed)
    optimizer_args = dict(learning_rate=config["learning_rate"], clipnorm=config["clipnorm"])
    if config["optimizer"] == "adamw":
        optimizer = tf.keras.optimizers.AdamW(weight_decay=config["weight_decay"], **optimizer_args)
    else:
        optimizer = tf.keras.optimizers.Adam(**optimizer_args)
    model.compile(optimizer=optimizer, loss=WeightedMultiLabelLoss(
        loss_type=config["loss"], negative_gamma=config["negative_gamma"],
        negative_margin=config["negative_margin"], name="weighted_multilabel_loss"), jit_compile=False)
    return model


# %% 3.5 Training, checkpointing and validation
def session_deadline(hours):
    """Convert an optional hourly budget to a monotonic deadline."""
    if hours is None:
        return math.inf
    if not math.isfinite(hours) or hours <= 0:
        raise ValueError("Set the time limit to a positive number of hours or None.")
    return time.monotonic() + hours * 3600


def check_stop(root, deadline):
    """Pause between units of work when a STOP file exists or the time budget expires."""
    stop_file = Path(root) / "STOP"
    if stop_file.exists():
        raise InterruptedError(f"Pause requested by {stop_file}.")
    if time.monotonic() >= deadline:
        raise InterruptedError("Session time budget reached.")


def learning_rate_at(config, epoch):
    """Return the learning rate for a one-based epoch across all promotion stages."""
    if config["lr_schedule"] == "cosine":
        # Use the same maximum horizon for every rung, including resumed rungs.
        fraction = (epoch-1) / max(1, MAX_EPOCHS-1)
        return config["learning_rate"] * (0.1 + 0.9*(1+math.cos(math.pi*fraction))/2)
    return config["learning_rate"]


def save_checkpoint(model, path):
    """Save the model and optimizer to a temporary file before replacing the checkpoint."""
    path = Path(path)
    temporary = path.with_name(path.stem + ".tmp.keras")
    model.save(temporary)  # Includes the optimizer and its current state.
    temporary.replace(path)


def prediction_function(model):
    """Build one inference function for variable batch sizes and bag lengths."""
    @tf.function(input_signature=[tf.TensorSpec((None, None, 1536), tf.float32),
                                  tf.TensorSpec((None, None), tf.bool)])
    def predict(features, mask):
        return model({"features": features, "mask": mask}, training=False)
    return predict


def train_model(config, data, run_dir, seed, root, deadline, target_epochs, stage, progress=None):
    """Resume from the latest complete epoch; preserve the best validation checkpoint."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    identity = dict(protocol=PROTOCOL, config=config, seed=seed, split_hash=data["split_hash"],
                    max_epochs=MAX_EPOCHS, patience=PATIENCE, min_epochs=MIN_EPOCHS)
    config_file = run_dir / "config.json"
    if config_file.exists() and read_json(config_file) != identity:
        raise ValueError("Trial configuration or data changed.")
    write_json(config_file, identity)
    state_file = run_dir / "epoch_state.json"
    state = read_json(state_file) if state_file.exists() else dict(
        epoch=0, best_epoch=0, best_score=-1.0, best_bce=1e30, wait=0,
        early_stopped=False, history=[], best_metrics=None)
    if state["epoch"] > target_epochs:
        raise ValueError("An earlier rung result is missing from a later checkpoint.")
    if state["epoch"] >= target_epochs or state["early_stopped"]:
        return state
    check_stop(root, deadline)
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    # Resume from the latest completed epoch, including optimizer state.
    # Restarting at the best epoch would repeat subsequent training steps.
    model = (tf.keras.models.load_model(run_dir / f"epoch_{state['epoch']:02d}.keras")
             if state["epoch"] else compiled_model(config, len(data["classes"]), seed))
    predict = prediction_function(model)

    class StopBetweenBatches(tf.keras.callbacks.Callback):
        def on_train_batch_begin(self, batch, logs=None):
            check_stop(root, deadline)

    try:
        for epoch in range(state["epoch"]+1, target_epochs+1):
            check_stop(root, deadline)
            started = time.monotonic()
            lr = learning_rate_at(config, epoch)
            model.optimizer.learning_rate.assign(lr)
            write_json(Path(root) / "STATUS.json", dict(phase="training", stage=stage, job=run_dir.name,
                completed_epochs=state["epoch"], target_epochs=target_epochs, best_balanced_ap=state["best_score"]))
            if progress is not None:
                progress(epoch)
            history = model.fit(make_dataset(data, "train", config, seed, epoch, training=True),
                                epochs=1, verbose=0, callbacks=[StopBetweenBatches()])
            train_loss = float(history.history["loss"][-1])
            truth, scores = collect_predictions(predict, data, "val", config, seed, root, deadline)
            metrics = source_metrics(data, "val", truth, scores, THRESHOLD)
            score = balanced_score(metrics, "macro_average_precision")
            all_metrics = next(row for row in metrics if row["source"] == "all")
            bce = all_metrics["binary_crossentropy"]
            if not np.isfinite([train_loss, score, bce]).all():
                raise FloatingPointError("Non-finite training or validation metric.")
            # Use the same validation objective for every training loss. Lower
            # unweighted BCE breaks ties in source-balanced average precision.
            improved = score > state["best_score"] + 1e-12 or (
                abs(score-state["best_score"]) <= 1e-12 and bce < state["best_bce"])
            save_checkpoint(model, run_dir / f"epoch_{epoch:02d}.keras")
            if improved:
                save_predictions(run_dir / f"val_epoch_{epoch:02d}.npz", data, "val", truth, scores)
                state.update(best_epoch=epoch, best_score=score, best_bce=bce,
                             best_metrics=metrics, wait=0)
            else:
                state["wait"] += 1
            values = {m["source"]: m for m in metrics}
            entry = dict(epoch=epoch, train_weighted_loss=train_loss, validation_bce=bce,
                         validation_balanced_ap=score, validation_macro_ap=all_metrics["macro_average_precision"],
                         audio_ap=values.get("audio", {}).get("macro_average_precision"),
                         soundscape_ap=values.get("soundscape", {}).get("macro_average_precision"),
                         soundscape_auc=values.get("soundscape", {}).get("macro_roc_auc"),
                         learning_rate=lr, seconds=time.monotonic()-started)
            state["history"].append(entry)
            state["epoch"] = epoch
            # Early stopping requires both the minimum training duration and
            # a full patience window without a better validation checkpoint.
            state["early_stopped"] = epoch >= MIN_EPOCHS and state["wait"] >= PATIENCE
            write_json(state_file, state)
            pd.DataFrame(state["history"]).to_csv(run_dir / "history.csv", index=False)
            # The atomic state references both the latest and best checkpoint.
            keep = {f"epoch_{epoch:02d}.keras", f"epoch_{state['best_epoch']:02d}.keras"}
            for path in run_dir.glob("epoch_*.keras"):
                if path.name not in keep:
                    path.unlink()
            for path in run_dir.glob("val_epoch_*.npz"):
                if path.name != f"val_epoch_{state['best_epoch']:02d}.npz":
                    path.unlink()
            write_json(Path(root) / "STATUS.json", dict(phase="training", stage=stage, job=run_dir.name,
                completed_epochs=epoch, target_epochs=target_epochs, best_balanced_ap=state["best_score"],
                last_epoch=entry, early_stopped=state["early_stopped"]))
            print(f"{stage} {run_dir.name} epoch {epoch}/{target_epochs}: "
                  f"loss={train_loss:.5f} val_balanced_AP={score:.5f} "
                  f"audio={entry['audio_ap']} soundscape={entry['soundscape_ap']} "
                  f"{entry['seconds']:.1f}s", flush=True)
            if progress is not None:
                progress(epoch, entry['seconds'])
            if state["early_stopped"]:
                break
    finally:
        del predict, model
        tf.keras.backend.clear_session()
        gc.collect()
    return state


# %% 3.6 Shared evaluation
def collect_predictions(predict, data, split, config, seed, root, deadline):
    """Restore manifest order after length-bucketed inference."""
    n, c = len(data["frames"][split]), len(data["classes"])
    scores = np.empty((n, c), dtype=np.float32)
    truth = np.empty((n, c), dtype=np.uint8)
    seen = np.zeros(n, dtype=bool)
    for inputs, target, indices in make_dataset(data, split, config, seed):
        check_stop(root, deadline)
        indices = indices.numpy()
        if seen[indices].any():
            raise ValueError("An evaluation bag was repeated.")
        scores[indices] = predict(inputs["features"], inputs["mask"]).numpy()
        truth[indices] = target.numpy().astype(np.uint8)
        seen[indices] = True
    if not seen.all() or not np.isfinite(scores).all() or not np.array_equal(
        truth, data["packed"][split]["truth"]
    ):
        raise ValueError("Evaluation examples or predictions are invalid.")
    return truth, scores


def evaluate_source(truth, probabilities, source, threshold=THRESHOLD):
    """All models use identical hard targets and unweighted evaluation metrics."""
    positives = truth.sum(axis=0)
    # AP requires a positive example here. ROC AUC also needs a negative,
    # so the two macro averages may cover different sets of species.
    ap_eligible = positives > 0
    auc_eligible = ap_eligible & (positives < len(truth))
    ap = [average_precision_score(truth[:, i], probabilities[:, i]) for i in np.flatnonzero(ap_eligible)]
    auc = [roc_auc_score(truth[:, i], probabilities[:, i]) for i in np.flatnonzero(auc_eligible)]
    # Report decisions at the supplied threshold and at a common 0.5.
    # AP and ROC AUC above use continuous scores without a decision cutoff.
    p, r, f1, _ = precision_recall_fscore_support(truth, probabilities >= threshold, average="micro", zero_division=0)
    fp, fr, ff, _ = precision_recall_fscore_support(truth, probabilities >= THRESHOLD, average="micro", zero_division=0)
    clipped = np.clip(probabilities.astype(np.float64), 1e-7, 1-1e-7)
    return dict(source=source, examples=len(truth), macro_roc_auc=float(np.mean(auc)) if auc else None,
                macro_average_precision=float(np.mean(ap)) if ap else None,
                roc_auc_eligible_classes=int(auc_eligible.sum()), average_precision_eligible_classes=int(ap_eligible.sum()),
                micro_precision=float(p), micro_recall=float(r), micro_f1=float(f1),
                fixed_05_micro_precision=float(fp), fixed_05_micro_recall=float(fr), fixed_05_micro_f1=float(ff),
                binary_crossentropy=float(-(truth*np.log(clipped)+(1-truth)*np.log1p(-clipped)).mean()),
                threshold=float(threshold))


def source_metrics(data, split, truth, probabilities, threshold=THRESHOLD):
    """Report pooled metrics and separate scores for each source present in the split."""
    frame = data["frames"][split]
    rows = []
    for source in ("all", *SOURCES):
        mask = np.ones(len(frame), dtype=bool) if source == "all" else frame.source.eq(source).to_numpy()
        if mask.any():
            rows.append(evaluate_source(truth[mask], probabilities[mask], source, threshold))
    return rows


def balanced_score(metrics, metric):
    """Equal contribution of the two sources; pilot data may contain one source."""
    values = [row[metric] for row in metrics if row["source"] in SOURCES and row[metric] is not None]
    if not values:
        raise ValueError(f"No source has an eligible {metric} score.")
    return float(np.mean(values))


def save_predictions(path, data, split, truth, scores):
    """Save predictions with their sample IDs and class order for later alignment checks."""
    path = Path(path)
    temporary = path.with_name(path.stem + ".tmp.npz")
    frame = data["frames"][split]
    np.savez_compressed(temporary, sample_ids=frame.sample_id.to_numpy(dtype=str),
                        recording_ids=frame.recording_id.to_numpy(dtype=str),
                        sources=frame.source.to_numpy(dtype=str), class_names=np.asarray(data["classes"]),
                        y_true=truth, y_probability=scores)
    temporary.replace(path)


def evaluate_model(model, data, split, config, seed, run_dir, root, deadline, threshold=THRESHOLD):
    """Save predictions and per-species metrics only for a requested fixed split."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    truth, scores = collect_predictions(prediction_function(model), data, split, config, seed, root, deadline)
    metrics = source_metrics(data, split, truth, scores, threshold)
    save_predictions(run_dir / f"{split}_predictions.npz", data, split, truth, scores)
    write_json(run_dir / f"{split}_metrics.json", metrics)
    frame = data["frames"][split]
    species_rows = []
    for source in SOURCES:
        mask = frame.source.eq(source).to_numpy()
        if not mask.any():
            continue
        y, probabilities = truth[mask], scores[mask]
        for i, name in enumerate(data["classes"]):
            positives = int(y[:, i].sum())
            precision, recall, f1, _ = precision_recall_fscore_support(
                y[:, i], probabilities[:, i] >= threshold, average="binary", zero_division=0)
            species_rows.append(dict(source=source, species=name, examples=len(y), positives=positives,
                roc_auc=float(roc_auc_score(y[:, i], probabilities[:, i])) if 0 < positives < len(y) else None,
                average_precision=float(average_precision_score(y[:, i], probabilities[:, i])) if positives else None,
                precision=float(precision), recall=float(recall), f1=float(f1)))
    pd.DataFrame(species_rows).to_csv(run_dir / f"{split}_species_metrics.csv", index=False)
    return metrics


# %% 3.7 One complete experiment
def run_trial(index, config, seed, data, root, deadline, target_epochs=MAX_EPOCHS,
              stage="baseline", progress=None):
    """A completed rung is immutable; the next rung continues its checkpoint."""
    root = Path(root)
    run_dir = root / "runs" / f"config_{index:02d}_seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    result_file = run_dir / ("result.json" if target_epochs == MAX_EPOCHS else f"rung_{target_epochs:02d}.json")
    if result_file.exists():
        record = read_json(result_file)
        if (record["config"] != config or record["split_hash"] != data["split_hash"]
                or record["protocol"] != PROTOCOL or record["seed"] != seed):
            raise ValueError("Completed trial belongs to a different experiment.")
        return record
    started = time.monotonic()
    state = train_model(config, data, run_dir, seed, root, deadline, target_epochs, stage, progress)
    record = dict(protocol=PROTOCOL, index=index, config=config, seed=seed, split_hash=data["split_hash"],
                  stage=stage, budget=target_epochs, actual_epochs=state["epoch"], best_epoch=state["best_epoch"],
                  early_stopped=state["early_stopped"], metrics=state["best_metrics"], score=state["best_score"],
                  training_seconds=float(sum(h["seconds"] for h in state["history"])),
                  last_session_seconds=time.monotonic()-started, test_used=False)
    # For final evaluation, pair the best checkpoint with the validation
    # predictions from that same epoch, even if training stopped later.
    if target_epochs == MAX_EPOCHS:
        for original, final in ((f"epoch_{state['best_epoch']:02d}.keras", "best_model.keras"),
                                (f"val_epoch_{state['best_epoch']:02d}.npz", "val_predictions.npz")):
            temporary = run_dir / (final + ".tmp")
            shutil.copy2(run_dir / original, temporary)
            temporary.replace(run_dir / final)
        record["checkpoint_sha256"] = hashlib.sha256((run_dir / "best_model.keras").read_bytes()).hexdigest()
    h = pd.DataFrame(state["history"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    axes[0].plot(h.epoch, h.train_weighted_loss, label="Training loss (configuration weights)")
    axes[0].plot(h.epoch, h.validation_bce, label="Validation BCE (unweighted)")
    axes[0].set(xlabel="Epoch", ylabel="Loss")
    axes[0].legend(fontsize=8)
    axes[1].plot(h.epoch, h.validation_balanced_ap, label="Equal-source validation AP")
    axes[1].plot(h.epoch, h.soundscape_ap, label="Soundscape AP")
    axes[1].set(xlabel="Epoch", ylabel="Macro AP")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(run_dir / "learning_curve.png", dpi=140)
    plt.close(fig)
    write_json(result_file, record)
    return record


# %% 4.1 Search space and sampling rules
# Lists are discrete choices; dictionaries describe continuous intervals.
INITIAL_SPACE = {
    "hidden_units": [64, 128, 256, 512], "hidden_layers": [1, 2, 3],
    "activation": ["relu", "leaky_relu", "swish"], "normalization": ["none", "layer"],
    "dropout": {"low": 0.0, "high": 0.5, "scale": "linear"},
    "pooling": ["attention", "max", "attention_max"], "batch_size": [8, 16, 32, 64],
    "learning_rate": {"low": 0.0001, "high": 0.003, "scale": "log"},
    "optimizer": ["adam", "adamw"],
    "weight_decay": {"low": 0.000001, "high": 0.001, "scale": "log", "include_zero": True},
    "lr_schedule": ["constant", "cosine"],
    "soundscape_weight": [1.0, 4.0, 8.0, 16.0, 32.0, 48.0],
    "secondary_weight": [0.25, 0.5, 1.0, 1.5, 2.0],
    "rating_ratio": [0.25, 0.5, 1.0, 2.0, 4.0],
    "class_balance_power": [0.0, 0.25, 0.5],
    "loss": ["bce", "asymmetric"], "negative_gamma": [1.0, 2.0, 4.0],
    "negative_margin": [0.0, 0.02, 0.05],
}
MODEL_PARAMETERS = list(INITIAL_SPACE)[:11]
WEIGHT_PARAMETERS = list(INITIAL_SPACE)[11:]
MAX_REFINEMENT_ROUNDS = 6
# A boundary can expand only inside these explicit numerical/compute limits.
BOUNDARY_RULES = {
    "hidden_units": (32, 1024, "multiply", 2), "hidden_layers": (1, 4, "add", 1),
    "batch_size": (4, 128, "multiply", 2), "dropout": (0.0, 0.8, "add", 0.15),
    "learning_rate": (0.00001, 0.01, "multiply", 3),
    "weight_decay": (0.0000001, 0.01, "multiply", 3),
    "soundscape_weight": (0.25, 192.0, "multiply", 2),
    "secondary_weight": (0.0625, 4.0, "multiply", 2),
    "rating_ratio": (0.0625, 16.0, "multiply", 2),
    "class_balance_power": (0.0, 1.0, "add", 0.25),
    "negative_gamma": (0.0, 8.0, "add", 2.0), "negative_margin": (0.0, 0.2, "add", 0.05),
}


def canonical_config(config):
    """Normalize inactive parameters so equivalent trials share a configuration."""
    config = dict(config)
    if config["optimizer"] == "adam":
        config["weight_decay"] = 0.0
    if config["loss"] == "bce":
        config["negative_gamma"] = config["negative_margin"] = 0.0
    for name in ("hidden_units", "hidden_layers", "batch_size"):
        config[name] = int(config[name])
    return config


def sample_column(spec, count, rng):
    """Randomized, stratified samples include the interval endpoints."""
    if count == 0:
        return []
    if isinstance(spec, dict):
        n = count - 1 if spec.get("include_zero") and count > 1 else count
        # Sample once per equal-width interval before shuffling. This spreads
        # a small number of trials across the chosen scale.
        positions = (np.arange(n) + rng.random(n)) / n
        if n >= 2:
            positions[0], positions[-1] = 0.0, 1.0
        lo, hi = spec["low"], spec["high"]
        if spec["scale"] == "log":
            values = np.exp(np.log(lo) + positions*(np.log(hi)-np.log(lo))).tolist()
        else:
            values = (lo + positions*(hi-lo)).tolist()
        if n >= 2:
            values[0], values[-1] = lo, hi  # Exact endpoint trials.
        if count > n:
            values.append(0.0)
    else:
        if count >= len(spec):
            values = [spec[i % len(spec)] for i in range(count)]
        elif all(isinstance(v, (float, int)) for v in spec) and count >= 2:
            values = [spec[i] for i in np.rint(np.linspace(0, len(spec)-1, count)).astype(int)]
        else:
            values = [spec[i] for i in rng.choice(len(spec), size=count, replace=False)]
    return [values[i] for i in rng.permutation(len(values))]


def create_search_plan():
    """Four weight, four model and four joint random configurations."""
    rng = np.random.default_rng(SEARCH_SEED)
    # Index 0 stays fixed. Trials 1-4 vary weights or loss, 5-8 vary
    # model or optimizer settings, and 9-12 combine both families.
    configs = [dict(BASELINE_CONFIG) for _ in range(13)]
    for names, indices in ((WEIGHT_PARAMETERS, [1, 2, 3, 4, 9, 10, 11, 12]),
                           (MODEL_PARAMETERS, [5, 6, 7, 8, 9, 10, 11, 12])):
        for name in names:
            if name in ("weight_decay", "negative_gamma", "negative_margin"):
                continue
            for i, value in zip(indices, sample_column(INITIAL_SPACE[name], len(indices), rng)):
                configs[i][name] = value
    # Sample dependent parameters only after the parent choices are known.
    # For example, the Adam trials do not use AdamW weight decay.
    for name, selected in (("weight_decay", [i for i, c in enumerate(configs) if c["optimizer"] == "adamw"]),
                           ("negative_gamma", [i for i, c in enumerate(configs) if c["loss"] == "asymmetric"]),
                           ("negative_margin", [i for i, c in enumerate(configs) if c["loss"] == "asymmetric"])):
        for i, value in zip(selected, sample_column(INITIAL_SPACE[name], len(selected), rng)):
            configs[i][name] = value
    candidates = [dict(index=i, family="baseline" if i == 0 else "weights" if i <= 4 else
                       "architecture" if i <= 8 else "joint", config=canonical_config(c))
                  for i, c in enumerate(configs)]
    fingerprints = [json.dumps(row["config"], sort_keys=True) for row in candidates]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("Initial configurations must be distinct.")
    return dict(protocol=PROTOCOL, candidates=candidates, search_space=INITIAL_SPACE,
                boundary_rules={k:list(v) for k,v in BOUNDARY_RULES.items()},
                search_seed=SEARCH_SEED, split_seed=SPLIT_SEED, training_seeds=TRAINING_SEEDS,
                rung_epochs=RUNG_EPOCHS, max_epochs=MAX_EPOCHS, patience=PATIENCE, min_epochs=MIN_EPOCHS,
                max_refinement_rounds=MAX_REFINEMENT_ROUNDS,
                batch_policy=dict(boundaries=BUCKET_BOUNDARIES, max_padded_windows=MAX_PADDED_WINDOWS,
                                  evaluation_batch_size=EVAL_BATCH_SIZE),
                objective="0.5 * audio macro AP + 0.5 * soundscape macro AP",
                checkpoint="maximum fixed validation objective; tie: lower unweighted BCE",
                threshold_selection="maximum equal-source validation micro F1; tie: nearest 0.5",
                test_used=False)


def active_parameter(config, name):
    """Check whether the chosen optimizer or loss uses this parameter."""
    if name == "weight_decay":
        return config["optimizer"] == "adamw"
    if name in ("negative_gamma", "negative_margin"):
        return config["loss"] == "asymmetric"
    return True


def boundary_checks(config, space):
    """Detect exact discrete boundaries and the outer 10% of continuous ranges."""
    result = []
    for name, (hard_low, hard_high, operation, size) in BOUNDARY_RULES.items():
        if not active_parameter(config, name):
            continue
        spec = space[name]
        value = config[name]
        if isinstance(spec, dict):
            lo, hi = spec["low"], spec["high"]
            if spec.get("include_zero") and value == 0:
                result.append(dict(parameter=name, direction="lower", value=value,
                                   old_boundary=0.0, new_boundary=None, reason="physical lower limit"))
                continue
            if spec["scale"] == "log":
                fraction = (math.log(value)-math.log(lo)) / (math.log(hi)-math.log(lo))
            else:
                fraction = (value-lo) / (hi-lo)
            directions = ["lower"] if fraction <= 0.1 else ["upper"] if fraction >= 0.9 else []
        else:
            lo, hi = min(spec), max(spec)
            directions = (["lower"] if value <= lo else []) + (["upper"] if value >= hi else [])
        for direction in directions:
            edge = lo if direction == "lower" else hi
            if operation == "multiply":
                proposed = edge/size if direction == "lower" else edge*size
            else:
                proposed = edge-size if direction == "lower" else edge+size
            proposed = min(hard_high, max(hard_low, proposed))
            proposed = int(proposed) if name in ("hidden_units", "hidden_layers", "batch_size") else float(proposed)
            expandable = proposed < edge if direction == "lower" else proposed > edge
            result.append(dict(parameter=name, direction=direction, value=value, old_boundary=edge,
                               new_boundary=proposed if expandable else None,
                               reason="expand" if expandable else "physical or configured compute limit"))
    return result


def local_value(name, spec, config, rng):
    """Perturb a value on its search scale or choose a nearby discrete alternative."""
    value = config[name]
    if isinstance(spec, dict):
        lo, hi = spec["low"], spec["high"]
        if spec["scale"] == "log":
            low, high = math.log(lo), math.log(hi)
            center = math.log(max(value, lo))
            return float(np.exp(np.clip(center + rng.normal(0, 0.2*(high-low)), low, high)))
        return float(np.clip(value + rng.normal(0, 0.2*(hi-lo)), lo, hi))
    if all(isinstance(v, (int, float)) for v in spec):
        options = sorted(spec)
        nearest = min(range(len(options)), key=lambda i:abs(options[i]-value))
        alternatives = [x for x in options[max(0,nearest-1):nearest+2] if x != value]
    else:
        alternatives = [v for v in spec if v != value]
    return alternatives[int(rng.integers(len(alternatives)))] if alternatives else value


def create_refinement(anchor, space, registry, round_number, local_count):
    """Test every expandable edge plus a small randomized neighborhood."""
    rng = np.random.default_rng(SEARCH_SEED + 1000*round_number)
    expanded = json.loads(json.dumps(space))
    existing = {json.dumps(row["config"], sort_keys=True) for row in registry}
    candidates = []
    checks = boundary_checks(anchor["config"], space)

    def add(config, family):
        config = canonical_config(config)
        key = json.dumps(config, sort_keys=True)
        if key not in existing:
            existing.add(key)
            candidates.append(dict(index=len(registry)+len(candidates), family=family, config=config))
            return candidates[-1]["index"]
        return None

    # Probe one boundary at a time with the other settings held fixed.
    # A missing proposal means this bound cannot expand under the search rules.
    for check in checks:
        if check["new_boundary"] is None:
            continue
        name, value = check["parameter"], check["new_boundary"]
        spec = expanded[name]
        if isinstance(spec, dict):
            spec["low" if check["direction"] == "lower" else "high"] = value
        else:
            expanded[name] = sorted(set(spec+[value]))
        config = dict(anchor["config"])
        config[name] = value
        check["candidate"] = add(config, f"boundary_{name}")
    # Local variants change two or three parameters, starting from the anchor.
    names = [name for name in expanded if active_parameter(anchor["config"], name)]
    made = 0
    for _ in range(100):
        if made >= local_count:
            break
        config = dict(anchor["config"])
        for name in rng.choice(names, size=min(len(names), 2+int(rng.integers(2))), replace=False):
            config[str(name)] = local_value(str(name), expanded[str(name)], config, rng)
        # A newly enabled optimizer or loss must have valid conditional parameters.
        if config["loss"] == "asymmetric" and config["negative_gamma"] == 0:
            config["negative_gamma"] = 2.0
        if add(config, "local_refinement") is not None:
            made += 1
    return dict(round=round_number, anchor=anchor["index"], boundary_checks=checks,
                previous_space=space, expanded_space=expanded, candidates=candidates)


# %% 4.2 Search summaries and progress
def summarize_search(root, plots=False):
    """Gather validation results by epoch budget and list full-budget trials separately."""
    root = Path(root)
    results = [read_json(p) for run in (root / "runs").glob("config_*")
               for p in [*run.glob("rung_*.json"), *run.glob("result.json")]]
    rows = []
    for record in results:
        overall = next(m for m in record["metrics"] if m["source"] == "all")
        sc = next((m for m in record["metrics"] if m["source"] == "soundscape"), {})
        audio = next((m for m in record["metrics"] if m["source"] == "audio"), {})
        rows.append(dict(index=record["index"], seed=record["seed"], stage=record["stage"],
                         budget=record["budget"], balanced_ap=record["score"], macro_ap=overall["macro_average_precision"],
                         macro_roc_auc=overall["macro_roc_auc"], audio_ap=audio.get("macro_average_precision"),
                         soundscape_ap=sc.get("macro_average_precision"), soundscape_auc=sc.get("macro_roc_auc"),
                         micro_f1=overall["micro_f1"], best_epoch=record["best_epoch"],
                         actual_epochs=record["actual_epochs"], training_seconds=record["training_seconds"],
                         **record["config"]))
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows).sort_values(["index", "seed", "budget"])
    temporary = root / "leaderboard.tmp.csv"
    frame.to_csv(temporary, index=False)
    temporary.replace(root / "leaderboard.csv")
    # Budget denotes the allowed epochs. A full-budget run can finish
    # earlier if the validation score stops improving.
    full = frame[frame.budget.eq(MAX_EPOCHS)]
    full.to_csv(root / "completed_models.csv", index=False)
    if plots:
        initial = frame[frame.seed.eq(42)]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for budget, group in initial.groupby("budget"):
            ax.scatter(group["index"], group.balanced_ap, label=f"Budget {budget} epochs", s=32)
        ax.set(xlabel="Configuration", ylabel="Equal-source validation macro AP", title="Multi-stage hyperparameter search")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(root / "search_results.png", dpi=150)
        plt.close(fig)
    return frame


# %% 4.3 Successive halving, boundary refinement and seed confirmation
class HpoProgress:
    """Track scheduled config/seed/budget jobs and estimate their remaining time."""

    def __init__(self, root, title):
        from tqdm.auto import tqdm

        self.root = Path(root)
        self.pending = {}
        self.completed = set()
        self.failed = set()
        self.seconds_per_epoch = []
        self.forecast_jobs = 0
        self.forecast_epochs = 0
        self.bar = tqdm(total=1, desc=title, unit="job", leave=True,
                        bar_format="{desc}: {bar} {n_fmt}/{total_fmt} {unit} [{elapsed}]{postfix}")

    def register(self, jobs, reuse_from=None):
        """Include new jobs and recognize completed work from the saved search."""
        for job in jobs:
            if job in self.pending or job in self.completed or job in self.failed:
                continue
            index, seed, budget = job
            name = f"config_{index:02d}_seed{seed}"
            folder = self.root / "runs" / name
            result_file = "result.json" if budget == MAX_EPOCHS else f"rung_{budget:02d}.json"
            result = folder / result_file
            if reuse_from is not None and not result.exists():
                result = Path(reuse_from) / "runs" / name / result_file
            if result.exists():
                saved = read_json(result)
                self.completed.add(job)
                if saved["actual_epochs"]:
                    self.seconds_per_epoch.append(saved["training_seconds"] / saved["actual_epochs"])
                continue
            if reuse_from is None and (folder / "failed.json").exists():
                self.failed.add(job)
                continue
            state = folder / "epoch_state.json"
            state = read_json(state) if state.exists() else {}
            self.seconds_per_epoch.extend(row["seconds"] for row in state.get("history", [])[-4:])
            remaining = max(0, budget - state.get("epoch", 0))
            self.pending[job] = 0 if state.get("early_stopped") else remaining
        self.refresh("Queued")

    def epoch(self, job, stage, epoch, seconds=None):
        """Update remaining work at epoch start and record timing after saving."""
        index, seed, budget = job
        self.pending[job] = max(0, budget - epoch + int(seconds is None))
        if seconds is not None:
            self.seconds_per_epoch.append(seconds)
        action = "epoch" if seconds is None else "saved epoch"
        self.refresh(f"{stage} | config {index:02d} | seed {seed} | {action} {epoch}/{budget}")

    def finish(self, job, failed=False):
        self.pending.pop(job, None)
        (self.failed if failed else self.completed).add(job)
        self.refresh("Between jobs")

    def refresh(self, status):
        """Estimate remaining time from recorded epoch durations and projected promotions."""
        self.bar.n = len(self.completed) + len(self.failed)
        self.bar.total = self.bar.n + len(self.pending) + self.forecast_jobs
        epochs = sum(self.pending.values()) + self.forecast_epochs
        if epochs == 0:
            eta = "0m"
        elif self.seconds_per_epoch:
            minutes = max(1, round(epochs * float(np.median(self.seconds_per_epoch[-24:])) / 60))
            hours, minutes = divmod(minutes, 60)
            eta = f"~{hours}h {minutes:02d}m" if hours else f"~{minutes}m"
        else:
            eta = "waiting for epoch timings"
        self.bar.set_postfix_str(
            f"{status} | done {len(self.completed)} | failed {len(self.failed)} | planned ETA {eta}",
            refresh=True)

    def close(self, status):
        self.refresh(status)
        self.bar.close()


def promotion_count(position, active):
    """Return the number of candidates to retain at a bracket rung."""
    return min(active, max(2, math.ceil(active/3)) if position == 0 else
               max(2, math.ceil(active/2)) if position == 1 else 2)


def try_trial(index, config, seed, data, root, deadline, budget, stage,
              required=False, progress=None):
    """An interrupted epoch is resumable; a failed trial does not block others."""
    root = Path(root)
    check_stop(root, deadline)
    run_dir = root / "runs" / f"config_{index:02d}_seed{seed}"
    completed = run_dir / ("result.json" if budget == MAX_EPOCHS else f"rung_{budget:02d}.json")
    failure = run_dir / "failed.json"
    if failure.exists() and not completed.exists():
        if required:
            raise RuntimeError(f"Required trial {run_dir.name} failed; see its error.txt and retry after repair.")
        return None
    job = (index, seed, budget)
    callback = (None if progress is None else
                lambda epoch, seconds=None: progress.epoch(job, stage, epoch, seconds))
    try:
        result = run_trial(index, config, seed, data, root, deadline, budget, stage, callback)
    # Propagate a requested pause without marking this configuration as failed.
    except InterruptedError:
        raise
    except Exception as exc:
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf8")
        if required:
            raise
        write_json(failure, dict(index=index, seed=seed, budget=budget, stage=stage,
                                 error_type=type(exc).__name__, error=str(exc)))
        print(f"Trial {run_dir.name} failed: {type(exc).__name__}: {exc}", flush=True)
        if progress is not None:
            progress.finish(job, failed=True)
        return None
    else:
        if progress is not None:
            progress.finish(job)
        return result
    finally:
        tf.keras.backend.clear_session()
        gc.collect()
        summarize_search(root)


def run_bracket(candidates, data, root, deadline, stage, progress=None):
    """One successive-halving bracket: 12 -> 4 -> 2 in the initial search."""
    root = Path(root)
    folder = root / "search" / stage
    folder.mkdir(parents=True, exist_ok=True)
    configs = {row["index"]: row["config"] for row in candidates}
    active = list(configs)
    for position, budget in enumerate(RUNG_EPOCHS):
        if not active:
            break
        if progress is not None:
            next_count = len(active)
            next_budget = budget
            progress.forecast_jobs = progress.forecast_epochs = 0
            for step, future_budget in enumerate([*RUNG_EPOCHS, MAX_EPOCHS][position+1:], position):
                next_count = promotion_count(step, next_count)
                progress.forecast_jobs += next_count
                progress.forecast_epochs += next_count * (future_budget - next_budget)
                next_budget = future_budget
            progress.register((index, 42, budget) for index in active)
        # Reuse the saved promotion only for the same ordered candidate list.
        # This keeps a resumed search on its original path.
        marker = folder / f"promotion_{budget:02d}.json"
        if marker.exists():
            decision = read_json(marker)
            if decision["candidates"] != active:
                raise ValueError("Saved promotion differs from the search plan.")
            active = decision["promoted"]
            continue
        scores = []
        for index in active:
            result = try_trial(index, configs[index], 42, data, root, deadline, budget, stage,
                               progress=progress)
            if result is not None:
                scores.append(result)
        # Rank by validation AP averaged equally across the two sources.
        # A lower configuration index breaks ties deterministically.
        ranked = sorted(scores, key=lambda record:(-record["score"], record["index"]))
        keep = promotion_count(position, len(active))
        promoted = [record["index"] for record in ranked[:keep]]
        write_json(marker, dict(candidates=active, budget=budget, promoted=promoted,
                               ranking=[dict(index=r["index"], score=r["score"]) for r in ranked]))
        print(f"{stage}: {len(active)} candidates at {budget} epochs; promoted {promoted}", flush=True)
        active = promoted
        summarize_search(root, plots=True)
    finalists = []
    if progress is not None:
        progress.forecast_jobs = progress.forecast_epochs = 0
        progress.register((index, 42, MAX_EPOCHS) for index in active)
    # Promoted trials resume at their latest completed epoch. The new
    # budget is a cumulative limit, not a fresh block of training epochs.
    for index in active:
        result = try_trial(index, configs[index], 42, data, root, deadline, MAX_EPOCHS, stage,
                           progress=progress)
        if result is not None:
            finalists.append(index)
    write_json(folder / "finalists.json", finalists)
    return finalists


def confirm_seeds(full_indices, registry, data, root, deadline, previous_winner=None, progress=None):
    """Repeat the two best full-budget non-baselines and baseline on three seeds."""
    root = Path(root)
    configs = {row["index"]:row["config"] for row in registry}
    records = {i:read_json(root / "runs" / f"config_{i:02d}_seed42" / "result.json") for i in set(full_indices)}
    # Shortlist by seed 42, then vary training seeds on the same split.
    # The spread measures training variation on this validation set.
    ranked = sorted((r for i,r in records.items() if i != 0), key=lambda r:(-r["score"],r["index"]))
    chosen = sorted(set([0, *(r["index"] for r in ranked[:2]),
                       *([previous_winner] if previous_winner is not None else [])]))
    if progress is not None:
        progress.register((index, seed, MAX_EPOCHS) for index in chosen for seed in TRAINING_SEEDS[1:])
    comparison = []
    for index in chosen:
        scores = [records[index]["score"]]
        for seed in TRAINING_SEEDS[1:]:
            result = try_trial(index, configs[index], seed, data, root, deadline, MAX_EPOCHS,
                               "seed_confirmation", required=index == 0, progress=progress)
            if result is not None:
                scores.append(result["score"])
        comparison.append(dict(index=index, mean=float(np.mean(scores)),
                               std=float(np.std(scores, ddof=1)) if len(scores)>1 else 0.0,
                               count=len(scores), seed_scores=scores))
    # Only compare means based on the complete, matched set of seeds.
    complete = [row for row in comparison if row["count"] == len(TRAINING_SEEDS)]
    if not complete:
        raise ValueError("No configuration completed all confirmation seeds.")
    complete.sort(key=lambda row:(-row["mean"],row["index"]))
    pd.DataFrame(comparison).sort_values("mean", ascending=False).to_csv(root / "seed_comparison.csv", index=False)
    return complete[0], comparison


def run_search(data, root, hours=TIME_LIMIT_HOURS, deadline=None):
    """Resume the fixed search plan, including recorded refinements and promotions."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    deadline = session_deadline(hours) if deadline is None else deadline
    plan = create_search_plan()
    plan["split_hash"] = data["split_hash"]
    if (root / "plan.json").exists() and read_json(root / "plan.json") != plan:
        raise ValueError("Search plan changed; use a new HPO directory.")
    write_json(root / "plan.json", plan)
    if (root / "selection.json").exists() and (root / "STATUS.json").exists() and read_json(
        root / "STATUS.json"
    ).get("phase") == "complete":
        return read_json(root / "selection.json")
    registry = list(plan["candidates"])
    space = json.loads(json.dumps(plan["search_space"]))
    progress = HpoProgress(root, "HPO search")
    outcome = "Stopped"
    try:
        check_stop(root, deadline)
        progress.register([(0, 42, MAX_EPOCHS)])
        try_trial(0, registry[0]["config"], 42, data, root, deadline, MAX_EPOCHS,
                  "baseline", required=True, progress=progress)
        full_indices = [0, *run_bracket(registry[1:], data, root, deadline, "coarse", progress)]
        winner = None
        round_notes = []
        for number in range(1, MAX_REFINEMENT_ROUNDS+1):
            # First refine the best full-budget seed-42 result. Later rounds
            # respond to the winner confirmed across independent training seeds.
            if number == 1:
                records = [read_json(root / "runs" / f"config_{i:02d}_seed42" / "result.json") for i in full_indices]
                anchor = min(records, key=lambda r:(-r["score"],r["index"]))
                local_count = 3
            else:
                anchor = registry[winner["index"]]
                local_count = 0
                if not any(c["new_boundary"] is not None for c in boundary_checks(anchor["config"], space)):
                    break
            folder = root / "search"
            folder.mkdir(exist_ok=True)
            path = folder / f"refinement_{number:02d}.json"
            proposed = create_refinement(anchor, space, registry, number, local_count)
            if path.exists() and read_json(path) != proposed:
                raise ValueError("Recorded refinement differs from the frozen search history.")
            write_json(path, proposed)
            space = proposed["expanded_space"]
            new = proposed["candidates"]
            registry.extend(new)
            write_json(root / "all_configs.json", registry)
            if new:
                full_indices.extend(run_bracket(new, data, root, deadline, f"refinement_{number:02d}", progress))
            previous = winner["index"] if winner is not None else None
            winner, comparison = confirm_seeds(full_indices, registry, data, root, deadline, previous, progress)
            summary = dict(round=number, winner=winner, seed_comparison=comparison,
                           checked_boundaries=proposed["boundary_checks"],
                           finalists=sorted(set(full_indices)))
            write_json(folder / f"confirmation_{number:02d}.json", summary)
            round_notes.append(summary)
        if winner is None:
            winner, _ = confirm_seeds(full_indices, registry, data, root, deadline, progress=progress)
        current = registry[winner["index"]]["config"]
        remaining = boundary_checks(current, space)
        # Use the mean to select a configuration. Fix the deployment seed in
        # advance to avoid selecting a seed for its unusually high score.
        selection = dict(protocol=PROTOCOL, index=winner["index"], config=current, deployment_seed=42,
                         mean_balanced_ap=winner["mean"], std_balanced_ap=winner["std"],
                         criterion=plan["objective"], split_hash=data["split_hash"],
                         final_search_space=space, final_boundary_checks=remaining,
                         expandable_boundaries_remaining=[c for c in remaining if c["new_boundary"] is not None],
                         refinement_rounds=len(round_notes), test_used=False)
        write_json(root / "all_configs.json", registry)
        write_json(root / "selection.json", selection)
        frame = summarize_search(root, plots=True)
        write_json(root / "STATUS.json", dict(phase="complete", winner=winner["index"],
                   completed_full_jobs=int(frame.budget.eq(MAX_EPOCHS).sum()),
                   recorded_rungs=len(frame), failed_jobs=len(list((root / "runs").glob("*/failed.json"))),
                   test_used=False, remaining_open_boundaries=len(selection["expandable_boundaries_remaining"])))
        outcome = "Complete"
        return selection
    except InterruptedError as exc:
        outcome = "Paused"
        frame = summarize_search(root, plots=True)
        previous = read_json(root / "STATUS.json") if (root / "STATUS.json").exists() else {}
        write_json(root / "STATUS.json", dict(phase="paused", reason=str(exc), last_progress=previous,
                   completed_full_jobs=int(frame.budget.eq(MAX_EPOCHS).sum()) if len(frame) else 0,
                   recorded_rungs=len(frame)))
        return None
    finally:
        progress.close(outcome)


# %% 4.4 Controlled comparison of training weights
def controlled_weight_study(data, search_root, hours=TIME_LIMIT_HOURS):
    """Compare eight weight combinations on validation and confirm any challenger."""
    from itertools import product

    search_root = Path(search_root)
    root = search_root / "controlled_weights"
    root.mkdir(exist_ok=True)
    deadline = session_deadline(hours)
    incumbent = read_json(search_root / "selection.json")
    if (read_json(search_root / "STATUS.json")["phase"] != "complete"
            or incumbent["split_hash"] != data["split_hash"]
            or incumbent["protocol"] != PROTOCOL):
        raise ValueError("Complete the matching Part 4.3 search first.")
    open_boundaries = incumbent.get("expandable_boundaries_remaining", [])
    for boundary in open_boundaries:
        print(f"Search boundary reached for {boundary['parameter']} "
              f"({boundary['direction']} bound {boundary['old_boundary']}). "
              f"Possible next bound: {boundary['new_boundary']}. "
              "The current validation selection will continue. "
              "To expand the search manually, see Section 4.1.", flush=True)
    registry = read_json(search_root / "all_configs.json")
    # Cross the three two-level weights while keeping the search winner's
    # architecture, optimizer and loss fixed. This yields eight combinations.
    levels = dict(soundscape_weight=[1.0, 4.0], rating_ratio=[1.0, 0.5],
                  class_balance_power=[0.0, 0.5])
    grid = []
    for values in product(*levels.values()):
        config = {**incumbent["config"], **dict(zip(levels, values))}
        index = next((r["index"] for r in registry if r["config"] == config), len(registry))
        if index == len(registry):
            registry.append(dict(index=index, family="controlled_weights", config=config))
        grid.append(index)

    plan = dict(protocol=PROTOCOL, split_hash=data["split_hash"], anchor=incumbent["index"],
                levels=levels, grid=grid, seeds=TRAINING_SEEDS, candidates=registry,
                max_epochs=MAX_EPOCHS, patience=PATIENCE, test_used=False)
    if (root / "plan.json").exists() and read_json(root / "plan.json") != plan:
        raise ValueError("The saved weight study belongs to a different experiment.")
    write_json(root / "plan.json", plan)
    write_json(root / "all_configs.json", registry)

    progress = HpoProgress(root, "HPO weight study")
    outcome = "Stopped"

    def measure(index, seed):
        check_stop(root, deadline)
        name = f"config_{index:02d}_seed{seed}"
        old = search_root / "runs" / name
        dest = root / "runs" / name
        config = registry[index]["config"]
        if (old / "result.json").exists() and not (dest / "result.json").exists():
            # Reuse a completed search trial only if its data, settings, seed and
            # budget match this grid entry. Verify the copied checkpoint separately.
            saved = read_json(old / "result.json")
            if (saved["protocol"] != PROTOCOL or saved["split_hash"] != data["split_hash"]
                    or saved["index"] != index or saved["config"] != config
                    or saved["seed"] != seed or saved["budget"] != MAX_EPOCHS):
                raise ValueError(f"Incompatible previous result for {name}.")
            dest.mkdir(parents=True, exist_ok=True)
            for filename in ("best_model.keras", "val_predictions.npz"):
                temporary = dest / (filename + ".tmp")
                shutil.copyfile(old / filename, temporary)
                if filename == "best_model.keras" and hashlib.sha256(
                        temporary.read_bytes()).hexdigest() != saved["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint hash mismatch for {name}.")
                temporary.replace(dest / filename)
            write_json(dest / "result.json", saved)
        job = (index, seed, MAX_EPOCHS)
        callback = lambda epoch, seconds=None: progress.epoch(job, "controlled weights", epoch, seconds)
        try:
            result = run_trial(index, config, seed, data, root, deadline, MAX_EPOCHS,
                               "controlled_weights", callback)
            progress.finish(job)
            return result
        finally:
            tf.keras.backend.clear_session()
            gc.collect()

    try:
        anchor = incumbent["index"]
        first_seed = TRAINING_SEEDS[0]
        jobs = [(index, first_seed, MAX_EPOCHS) for index in [*grid, 0]]
        jobs.extend((anchor, seed, MAX_EPOCHS) for seed in TRAINING_SEEDS[1:])
        progress.register(jobs, reuse_from=search_root)
        rows = []
        for index in grid:
            record = measure(index, TRAINING_SEEDS[0])
            source_ap = {m["source"]: m["macro_average_precision"] for m in record["metrics"]}
            rows.append(dict(index=index, **{k: record["config"][k] for k in levels},
                             audio_ap=source_ap["audio"], soundscape_ap=source_ap["soundscape"],
                             balanced_ap=record["score"], best_epoch=record["best_epoch"]))
            table = pd.DataFrame(rows)
            temporary = root / "weight_comparison.tmp.csv"
            table.to_csv(temporary, index=False)
            temporary.replace(root / "weight_comparison.csv")
            print(f"Weight comparison {len(rows)}/8: config {index}, AP {record['score']:.5f}", flush=True)

        # Compare the strongest seed-42 challenger with the incumbent on matched seeds.
        best = max(rows, key=lambda row: row["balanced_ap"])
        finalists = [anchor]
        if best["balanced_ap"] > measure(anchor, TRAINING_SEEDS[0])["score"]:
            finalists.append(best["index"])
            progress.register(((best["index"], seed, MAX_EPOCHS) for seed in TRAINING_SEEDS[1:]),
                              reuse_from=search_root)
        comparisons = []
        for index in finalists:
            scores = [measure(index, seed)["score"] for seed in TRAINING_SEEDS]
            comparisons.append(dict(index=index, scores=scores, mean=float(np.mean(scores))))
        # The first seed screens challengers. The final choice uses mean
        # validation AP across the matched seeds, before scoring the test set.
        winner = max(comparisons, key=lambda row: row["mean"])
        measure(0, TRAINING_SEEDS[0])  # Part 5 also needs the baseline checkpoint.
        selection = dict(protocol=PROTOCOL, split_hash=data["split_hash"], index=winner["index"],
                         config=registry[winner["index"]]["config"], deployment_seed=TRAINING_SEEDS[0],
                         mean_balanced_ap=winner["mean"], confirmation=comparisons, test_used=False,
                         design="fixed two-level weight comparison",
                         expandable_boundaries_remaining=open_boundaries)
        write_json(root / "selection.json", selection)
        write_json(root / "STATUS.json", dict(phase="complete", combinations=len(rows), winner=winner["index"]))
        outcome = "Complete"
        return table
    except InterruptedError as exc:
        outcome = "Paused"
        write_json(root / "STATUS.json", dict(phase="paused", reason=str(exc)))
        raise
    finally:
        progress.close(outcome)


# %% 5.1 Freeze the models and choose decision thresholds on validation
def select_threshold(data, run_dir, output):
    """Choose a global threshold from saved validation predictions only."""
    with np.load(Path(run_dir) / "val_predictions.npz", allow_pickle=False) as saved:
        expected = data["frames"]["val"].sample_id.to_numpy(dtype=str)
        if not np.array_equal(saved["sample_ids"], expected) or not np.array_equal(
            saved["class_names"], np.asarray(data["classes"])
        ) or not np.array_equal(saved["y_true"], data["packed"]["val"]["truth"]):
            raise ValueError("Validation threshold inputs do not match the fixed split.")
        truth, scores = saved["y_true"].astype(bool), saved["y_probability"]
    masks = {source: data["frames"]["val"].source.eq(source).to_numpy() for source in SOURCES}
    masks = {source: mask for source, mask in masks.items() if mask.any()}
    subsets = {source: (truth[mask], scores[mask]) for source, mask in masks.items()}
    rows = []
    # Sweep 0.01 to 0.99 over the saved validation probabilities. No new
    # model fit or inference pass is needed for these 99 thresholds.
    for step in range(1, 100):
        threshold = step/100
        row = dict(threshold=threshold)
        for source, (target, prob) in subsets.items():
            predicted = prob >= threshold
            tp = int(np.logical_and(predicted, target).sum())
            denominator = int(predicted.sum()) + int(target.sum())
            row[f"{source}_micro_f1"] = 2*tp/denominator if denominator else 0.0
        # Each source contributes one micro F1 so the larger clip collection
        # cannot dominate the threshold chosen for this model.
        row["balanced_micro_f1"] = float(np.mean([row[f"{source}_micro_f1"] for source in subsets]))
        rows.append(row)
    # Maximize mean F1, then prefer proximity to 0.5 and finally the lower threshold.
    chosen = min(rows, key=lambda r:(-r["balanced_micro_f1"], abs(r["threshold"]-0.5), r["threshold"]))
    pd.DataFrame(rows).to_csv(output, index=False)
    return chosen


def freeze_evaluation_setup(data, root):
    """Lock the validation-selected checkpoint and threshold before seeing test scores."""
    root = Path(root)
    selection = read_json(root / "selection.json")
    plan = read_json(root / "plan.json")
    registry = read_json(root / "all_configs.json")
    if read_json(root / "STATUS.json").get("phase") != "complete":
        raise ValueError("Complete the search before final evaluation.")
    if selection["split_hash"] != data["split_hash"] or plan["split_hash"] != data["split_hash"]:
        raise ValueError("The evaluation split differs from the search split.")
    winner = selection["index"]
    if selection["config"] != registry[winner]["config"] or selection["deployment_seed"] != 42:
        raise ValueError("The frozen selection differs from the search registry.")
    output = root / "final_evaluation"
    output.mkdir(exist_ok=True)
    models = []
    # Use the same preselected training seed for both models. Each gets
    # its own validation threshold because their score distributions can differ.
    for index in sorted(set([0, winner])):
        run = root / "runs" / f"config_{index:02d}_seed42"
        record = read_json(run / "result.json")
        if (record["config"] != registry[index]["config"] or record["seed"] != 42
                or record["split_hash"] != data["split_hash"] or record["protocol"] != PROTOCOL):
            raise ValueError("Checkpoint provenance differs from the selected configuration.")
        checkpoint_hash = hashlib.sha256((run / "best_model.keras").read_bytes()).hexdigest()
        if checkpoint_hash != record["checkpoint_sha256"]:
            raise ValueError("A saved checkpoint changed.")
        threshold = select_threshold(data, run, output / f"threshold_config_{index:02d}.csv")
        models.append(dict(index=index, model="Baseline" if index == 0 else "Optimized",
                           config=record["config"], seed=42, checkpoint_sha256=checkpoint_hash,
                           threshold=threshold["threshold"], validation_threshold_score=threshold["balanced_micro_f1"],
                           threshold_selection="validation equal-source micro F1"))
    setup = dict(protocol=PROTOCOL, split_hash=data["split_hash"], selected_index=winner,
                 fixed_comparison_threshold=THRESHOLD, models=models, test_used_for_selection=False)
    # Persist model identities and thresholds before loading test predictions.
    # Reject any later attempt to reuse this folder with a different setup.
    path = output / "frozen_setup.json"
    if path.exists() and read_json(path) != setup:
        raise ValueError("The frozen evaluation setup changed.")
    write_json(path, setup)
    return setup


# %% 5.2 Verify split separation and species coverage
def audit_final_split(data, root):
    """Recheck split isolation and save the species coverage used for final scoring."""
    return audit_evaluation_split(data, root, Path(root) / "final_evaluation")


# %% 5.3 Evaluate the frozen models
def evaluate_frozen_models(data, root, setup, hours=TIME_LIMIT_HOURS, deadline=None):
    """Evaluate the locked checkpoints on each split and collect unweighted metrics."""
    root = Path(root)
    output = root / "final_evaluation"
    deadline = session_deadline(hours) if deadline is None else deadline
    rows = []
    for entry in setup["models"]:
        index, config = entry["index"], entry["config"]
        checkpoint = root / "runs" / f"config_{index:02d}_seed42" / "best_model.keras"
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != entry["checkpoint_sha256"]:
            raise ValueError("Frozen checkpoint changed.")
        tf.keras.backend.clear_session()
        # Inference uses the saved weights only. All models share the same
        # evaluation metrics regardless of the loss used to train them.
        model = tf.keras.models.load_model(checkpoint, compile=False)
        dest = output / f"config_{index:02d}"
        dest.mkdir(exist_ok=True)
        try:
            for split in SPLITS:
                check_stop(root, deadline)
                marker = dest / f"{split}_complete.json"
                files = [dest / f"{split}_{name}" for name in
                         ("metrics.json", "predictions.npz", "species_metrics.csv")]
                # Reuse a completed split only if all output files exist and its saved
                # checkpoint, split fingerprint and decision threshold still match.
                proof = dict(checkpoint=entry["checkpoint_sha256"], split_hash=data["split_hash"],
                             threshold=entry["threshold"])
                write_json(output / "STATUS.json", dict(phase="evaluating", model=entry["model"], split=split))
                if marker.exists() and all(path.exists() for path in files):
                    if read_json(marker) != proof:
                        raise ValueError("Cached evaluation provenance changed.")
                    metrics = read_json(files[0])
                else:
                    metrics = evaluate_model(model, data, split, config, 42, dest, root, deadline,
                                             threshold=entry["threshold"])
                    write_json(marker, proof)
                rows.extend(dict(index=index, model=entry["model"], split=split, **m) for m in metrics)
                print(f"Evaluated {entry['model']} {split}", flush=True)
        finally:
            del model
            tf.keras.backend.clear_session()
            gc.collect()
    table = pd.DataFrame(rows)
    table.to_csv(output / "comparison.csv", index=False)
    write_json(output / "comparison.json", rows)
    return table


# %% 5.4 Model comparison
def plot_final_comparison(table, root, setup):
    """Plot macro AP by split and source, paired species AP and validation F1 curves."""
    output = Path(root) / "final_evaluation"
    order = [entry["model"] for entry in setup["models"]]

    def plot_bars(frame, category, categories, title, filename):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        positions = np.arange(len(categories))
        width = 0.7/len(order)
        for j, model_name in enumerate(order):
            values = frame[frame.model.eq(model_name)].set_index(category).reindex(categories).macro_average_precision
            bars = ax.bar(positions+(j-(len(order)-1)/2)*width, values, width, label=model_name)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=9)
        ax.set(xticks=positions, xticklabels=categories, ylim=(0, 1.08), ylabel="Macro AP", title=title)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / filename, dpi=160)
        plt.close(fig)

    plot_bars(table[table.source.eq("all")], "split", list(SPLITS),
              "Baseline and optimized model: pooled data", "split_macro_ap.png")
    plot_bars(table[table.split.eq("test") & table.source.ne("all")], "source", list(SOURCES),
              "Test macro AP by recording source", "test_source_macro_ap.png")
    if len(setup["models"]) == 2:
        winner = next(entry["index"] for entry in setup["models"] if entry["index"] != 0)
        baseline = pd.read_csv(output / "config_00" / "test_species_metrics.csv", dtype={"species":str})
        optimized = pd.read_csv(output / f"config_{winner:02d}" / "test_species_metrics.csv", dtype={"species":str})
        # Align by source and species rather than CSV row order. Check that
        # the paired scores refer to the same number of positive examples.
        species = baseline.merge(optimized,on=["source","species"],suffixes=("_baseline","_optimized"),validate="one_to_one")
        if not species.positives_baseline.eq(species.positives_optimized).all():
            raise ValueError("Model test example support differs.")
        species["ap_difference"] = species.average_precision_optimized-species.average_precision_baseline
        species.to_csv(output / "test_species_comparison.csv", index=False)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharex=True, sharey=True)
        for ax, source in zip(axes,SOURCES):
            # Omit species without positives. Mark low support because a single
            # positive interval can strongly affect AP for a rare species.
            subset = species[species.source.eq(source)&species.positives_baseline.gt(0)]
            for low, color, label in [(False,"#2166ac","At least 5 positives"),(True,"#e69528","1–4 positives")]:
                chosen = subset.positives_baseline.lt(5) == low
                ax.scatter(subset.loc[chosen,"average_precision_baseline"],subset.loc[chosen,"average_precision_optimized"],
                           s=25, alpha=0.7, color=color, label=label)
            ax.plot([0,1],[0,1],"--",color="gray",linewidth=1)
            ax.set(title=f"{source}: {len(subset)} species",xlabel="Baseline AP",xlim=(-0.03,1.03),ylim=(-0.03,1.03))
            ax.legend(fontsize=8,loc="lower right")
        axes[0].set_ylabel("Optimized AP")
        fig.suptitle("Held-out species comparison; window counts are not independent recordings")
        fig.tight_layout()
        fig.savefig(output / "test_species_ap.png",dpi=160)
        plt.close(fig)
    fig, ax = plt.subplots(figsize=(8,4))
    for entry in setup["models"]:
        curve = pd.read_csv(output / f"threshold_config_{entry['index']:02d}.csv")
        ax.plot(curve.threshold,curve.balanced_micro_f1,label=entry["model"])
        ax.scatter(entry["threshold"],entry["validation_threshold_score"])
    ax.set(xlabel="Decision threshold",ylabel="Equal-source validation micro F1",title="Validation threshold selection")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "validation_thresholds.png",dpi=150)
    plt.close(fig)


# %% 5.5 Final comparison
def final_evaluation(data, root, test_audit_confirmed=False, hours=TIME_LIMIT_HOURS, deadline=None):
    """Freeze the validation choices, audit the split and report the held-out comparison."""
    if not test_audit_confirmed:
        raise ValueError("Review the evaluation protocol before enabling the final test.")
    root = Path(root)
    setup = freeze_evaluation_setup(data, root)
    output = root / "final_evaluation"
    audit_final_split(data, root)
    try:
        table = evaluate_frozen_models(data, root, setup, hours, deadline)
        plot_final_comparison(table, root, setup)
        # Recheck that the selected checkpoints and thresholds still match
        # the setup recorded before evaluation.
        assert setup == freeze_evaluation_setup(data, root)
        write_json(output / "STATUS.json", dict(phase="complete", models=len(setup["models"]),
            metric_rows=len(table), test_used_for_selection=False, checkpoints_unchanged=True))
        return table
    except InterruptedError as exc:
        write_json(output / "STATUS.json", dict(phase="paused", reason=str(exc)))
        raise
