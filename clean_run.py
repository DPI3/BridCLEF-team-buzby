"""Execute a private copy of the submission and compare its outputs to the recorded run."""
import argparse
import csv
import getpass
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path


def read_json(path):
    """Load one UTF-8 experiment record."""
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path, keys=("model", "split", "source")):
    """Match rows by identity even when a rerun writes them in a different order."""
    indexed = {}
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in keys)
            if key in indexed:
                raise ValueError(f"Duplicate row {key} in {path}")
            indexed[key] = row
    return indexed


def assignment_hash(folder):
    """Hash sorted sample-to-split pairs independently of paths and feature bytes."""
    assignments = []
    for split in ("train", "val", "test"):
        with (folder / f"{split}_manifest.csv").open(newline="", encoding="utf-8") as stream:
            assignments.extend((row["sample_id"], split) for row in csv.DictReader(stream))
    return hashlib.sha256(json.dumps(sorted(assignments), separators=(",", ":")).encode()).hexdigest()


def compare(reference, output, manifest_root):
    """Compare a completed evaluation with the run reported in the paper."""
    status = read_json(output / "STATUS.json")
    if (status["phase"] != "complete" or status["test_used_for_selection"]
            or not status.get("checkpoints_unchanged", True)):
        raise RuntimeError("The frozen evaluation has not completed successfully.")

    new = rows(output / "comparison.csv")
    old = rows(reference / "comparison.csv")
    common = sorted(old.keys() & new.keys())
    setup = read_json(output / "frozen_setup.json")
    original = read_json(reference / "frozen_setup.json")
    fields = ("macro_average_precision", "macro_roc_auc", "micro_precision", "micro_recall",
              "micro_f1", "binary_crossentropy", "threshold")
    differences = []
    for key in common:
        for field in fields:
            left, right = old[key][field], new[key][field]
            # A missing metric is undefined for that subset. Report a difference
            # only when both runs supply a numeric value.
            if left or right:
                delta = float(right) - float(left) if left and right else None
                differences.append(dict(model=key[0], split=key[1], source=key[2],
                                        metric=field, reference=left, observed=right, delta=delta))

    # The compact release contains coverage counts and a full fingerprint.
    # Neither provides a separate membership digest or an ordered list of labels.
    # Keep unavailable checks distinct from both a match and an actual mismatch.
    unavailable = {}
    metadata = reference / "reference.json"
    expected_hash = read_json(metadata).get("assignment_sha256") if metadata.is_file() else None
    assignments_match = None
    have_manifests = all((manifest_root / f"{split}_manifest.csv").is_file() for split in ("train", "val", "test"))
    if expected_hash and have_manifests:
        assignments_match = assignment_hash(manifest_root) == expected_hash
    else:
        unavailable["bag_assignments_match"] = (
            "No independent assignment digest in the reference." if not expected_hash
            else "Missing rerun split manifests."
        )

    class_order_matches = None
    labels = "class_names.json"
    if (reference / labels).is_file() and (manifest_root / labels).is_file():
        class_order_matches = read_json(reference / labels) == read_json(manifest_root / labels)
    else:
        unavailable["class_order_matches"] = "Missing ordered class list for one or both runs."

    # Equal counts can coexist with different bag assignments. Compare all
    # coverage columns by split and source, independently of the metric rows.
    coverage_key = ("split", "source")
    coverage_matches = None
    if (reference / "split_coverage.csv").is_file() and (output / "split_coverage.csv").is_file():
        coverage_matches = (rows(reference / "split_coverage.csv", coverage_key)
                            == rows(output / "split_coverage.csv", coverage_key))
    else:
        unavailable["split_coverage_matches"] = "Missing split_coverage.csv for one or both runs."

    same_rows = bool(common) and new.keys() == old.keys()
    return dict(
        reference_index=original["selected_index"],
        observed_index=setup["selected_index"],
        bag_assignments_match=assignments_match,
        class_order_matches=class_order_matches,
        unavailable_checks=unavailable,
        full_export_fingerprint_matches=original["split_hash"] == setup["split_hash"],
        split_coverage_matches=coverage_matches,
        evaluation_rows_match=same_rows,
        only_in_reference=sorted(old.keys() - new.keys()),
        only_in_rerun=sorted(new.keys() - old.keys()),
        sample_counts_match=same_rows and all(old[k]["examples"] == new[k]["examples"] for k in common),
        eligible_species_counts_match=same_rows and all(
            old[k][field] == new[k][field] for k in common
            for field in ("roc_auc_eligible_classes", "average_precision_eligible_classes")
        ),
        selected_settings_match=(
            {m["model"]: m["config"] for m in original["models"]}
            == {m["model"]: m["config"] for m in setup["models"]}
        ),
        metric_differences=differences,
    )


def main():
    """Run an isolated notebook copy with the launcher's Python environment and save diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="Empty run directory on first launch")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    work = args.work.resolve()
    if work == repo or repo in work.parents:
        parser.error("Choose a run directory outside the submitted repository.")
    work.mkdir(parents=True, exist_ok=True)
    if not args.resume and any(work.iterdir()):
        parser.error("A fresh run needs an empty directory. Use --resume for an existing run.")
    source = repo / "Birdclef_Buzby.ipynb"
    local = work / source.name
    # Resume the saved notebook copy so later edits in the repository
    # cannot silently change the code halfway through a run.
    if args.resume:
        if not local.is_file():
            parser.error("The run has no saved notebook. Start a new directory.")
        if local.read_bytes() != source.read_bytes():
            print("Resuming the saved notebook version from this run directory.", flush=True)
    else:
        shutil.copyfile(source, local)
    import nbformat
    from nbclient import NotebookClient
    from jupyter_client.kernelspec import KernelSpecManager

    # Bind the kernel to exactly the interpreter that launched the verification.
    kernel_root = work / "kernels"
    kernel = kernel_root / "coursework"
    kernel.mkdir(parents=True, exist_ok=True)
    (kernel / "kernel.json").write_text(json.dumps(dict(argv=[sys.executable, "-m", "ipykernel_launcher",
        "-f", "{connection_file}"], display_name="Coursework clean run", language="python")), encoding="utf-8")
    os.environ["KAGGLEHUB_CACHE"] = str(work / "data")
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    # Keep credentials out of notebook cells and their saved outputs.
    if not os.environ.get("KAGGLE_API_TOKEN"):
        os.environ["KAGGLE_API_TOKEN"] = getpass.getpass("Kaggle API token (hidden): ").strip()
    if not os.environ["KAGGLE_API_TOKEN"]:
        parser.error("A Kaggle API token is needed for an independent download.")
    book = nbformat.read(local, as_version=4)
    for cell in book.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    client = NotebookClient(book, timeout=None, kernel_name="coursework",
        resources={"metadata": {"path": str(work)}})
    client.km = client.create_kernel_manager()
    client.km.kernel_spec_manager = KernelSpecManager(kernel_dirs=[str(kernel_root)])
    client.owns_km = True
    def progress(cell, cell_index):
        print(f"Cell {cell_index + 1}/{len(book.cells)}  {cell.source.splitlines()[0][:90] if cell.source else ''}", flush=True)
    client.on_cell_start = progress
    print("Notebook SHA256", hashlib.sha256(local.read_bytes()).hexdigest(), flush=True)
    # Preserve the executed cells even if a later stage pauses or fails.
    try:
        client.execute()
    finally:
        nbformat.write(book, work / "executed.ipynb")
    hpo = work / "data" / "prepared" / "coursework_balanced_hpo"
    # Use the same frozen configurations and metrics as the report and README.
    reference = Path("results") / "clean_run"
    comparison = compare(repo / reference, hpo / "controlled_weights" / "final_evaluation", hpo)
    comparison["reference"] = reference.as_posix()
    for check, reason in comparison["unavailable_checks"].items():
        print(f"Not verified: {check}. {reason}", flush=True)
    (work / "reproduction.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print("Finished. Review per-metric deltas in", work / "reproduction.json", flush=True)


if __name__ == "__main__":
    main()
