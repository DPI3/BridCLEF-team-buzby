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
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return {(row["model"], row["split"], row["source"]): row for row in csv.DictReader(stream)}


def assignment_hash(folder):
    assignments = []
    for split in ("train", "val", "test"):
        with (folder / f"{split}_manifest.csv").open(newline="", encoding="utf-8") as stream:
            assignments.extend((row["sample_id"], split) for row in csv.DictReader(stream))
    return hashlib.sha256(json.dumps(sorted(assignments), separators=(",", ":")).encode()).hexdigest()


def compare(reference, output, manifest_root):
    new = rows(output / "comparison.csv")
    old = rows(reference / "comparison.csv")
    common = sorted(old.keys() & new.keys())
    setup = read_json(output / "frozen_setup.json")
    original = read_json(reference / "frozen_setup.json")
    fields = ("macro_average_precision", "macro_roc_auc", "micro_f1", "binary_crossentropy", "threshold")
    differences = []
    for key in common:
        for field in fields:
            left, right = old[key][field], new[key][field]
            if left or right:
                delta = float(right) - float(left) if left and right else None
                differences.append(dict(model=key[0], split=key[1], source=key[2],
                                        metric=field, reference=left, observed=right, delta=delta))
    status = read_json(output / "STATUS.json")
    if status["phase"] != "complete" or status["test_used_for_selection"]:
        raise RuntimeError("The frozen evaluation has not completed successfully.")
    return dict(bag_assignments_match=assignment_hash(manifest_root) == read_json(reference / "reference.json")["assignment_sha256"],
                full_export_fingerprint_matches=original["split_hash"] == setup["split_hash"],
                evaluation_rows_match=new.keys() == old.keys(),
                only_in_reference=sorted(old.keys()-new.keys()), only_in_rerun=sorted(new.keys()-old.keys()),
                class_order_matches=read_json(reference / "class_names.json") == read_json(manifest_root / "class_names.json"),
                sample_counts_match=bool(common) and all(old[k]["examples"] == new[k]["examples"] for k in common),
                eligible_species_counts_match=bool(common) and all(old[k][f] == new[k][f] for k in common for f in
                    ("roc_auc_eligible_classes", "average_precision_eligible_classes")),
                selected_settings_match=[m["config"] for m in original["models"]] == [m["config"] for m in setup["models"]],
                metric_differences=differences)


def main():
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
    source = repo / "Milestone_2.ipynb"
    local = work / source.name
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
    try:
        client.execute()
    finally:
        nbformat.write(book, work / "executed.ipynb")
    hpo = work / "data" / "prepared" / "coursework_balanced_hpo"
    comparison = compare(repo / "results" / "coursework_final", hpo / "controlled_weights" / "final_evaluation", hpo)
    (work / "reproduction.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print("Finished. Review per-metric deltas in", work / "reproduction.json", flush=True)


if __name__ == "__main__":
    main()
