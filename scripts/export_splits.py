#!/usr/bin/env python3
"""Export the loader's fixed train/validation/test indices.

The paper uses one split for paired methods and outer seeds.  The checked-in
loaders reconstruct that split from seed 20, but a reproducibility bundle
should also retain the concrete arrays.  This command writes a compressed
``split_indices.npz`` plus a SHA-256 sidecar named ``splits.sha256``.

Example (from the repository root)::

    python -B scripts/export_splits.py --dataset germanA \
        --data-root dataset --output artifacts/germanA/split_indices.npz

The payload contains the three index arrays and fingerprints for the dataset,
labels, and sensitive vector.  It does not contain private metadata or model
outputs.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from fairness_utils import load_dataset  # noqa: E402
from split_utils import (  # noqa: E402
    CANONICAL_LOADER_SPLIT_SEED,
    SPLIT_SCHEMA_VERSION,
    array_digest,
    directory_manifest,
    load_fixed_split,
    split_index_digest,
    write_sidecar,
)


PAPER_DATASETS = ("nba", "bailA", "creditA", "germanA", "pokec_n", "pokec_z", "syn1", "syn2")
# Keep the exporter and consumer on one protocol definition.
LOADER_SPLIT_SEED = CANONICAL_LOADER_SPLIT_SEED


def _as_indices(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    if result.ndim != 1 or result.dtype.kind not in "iu":
        raise ValueError(f"loader returned an invalid split array: shape={result.shape}, dtype={result.dtype}")
    return np.asarray(result, dtype=np.int64)


def _resolve_inside_repo(path: Path, label: str) -> Path:
    """Resolve a path and reject accidental writes outside the repository."""
    resolved = path if path.is_absolute() else REPO_ROOT / path
    resolved = resolved.resolve()
    try:
        resolved.relative_to(REPO_ROOT)
    except ValueError as error:
        raise ValueError(f"{label} must be inside the repository: {path}") from error
    return resolved


def export_split(dataset: str, data_root: Path, output: Path, *, force: bool = False) -> dict[str, Any]:
    dataset = dataset.strip()
    if dataset not in PAPER_DATASETS:
        raise ValueError(f"unsupported paper dataset {dataset!r}; choose one of {PAPER_DATASETS}")
    data_root = data_root if data_root.is_absolute() else REPO_ROOT / data_root
    data_root = data_root.resolve()
    dataset_dir = (data_root / dataset).resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {dataset_dir}")

    output = _resolve_inside_repo(output, "--output")
    if output.suffix.lower() != ".npz":
        raise ValueError("--output must use the .npz suffix")
    if output.exists() and not force:
        raise FileExistsError(f"refusing to overwrite existing split file: {output}; pass --force explicitly")
    output.parent.mkdir(parents=True, exist_ok=True)

    loaded = load_dataset(dataset, str(data_root))
    if len(loaded) != 7:
        raise ValueError("load_dataset returned an unexpected tuple; expected adjacency, features, labels, 3 splits, sensitive")
    _, features, labels, idx_train, idx_val, idx_test, sensitive = loaded
    del features
    arrays = {
        "idx_train": _as_indices(idx_train),
        "idx_val": _as_indices(idx_val),
        "idx_test": _as_indices(idx_test),
    }
    n_nodes = int(np.asarray(labels).shape[0])
    labels_array = labels.detach().cpu().numpy() if hasattr(labels, "detach") else np.asarray(labels)
    sensitive_array = sensitive.detach().cpu().numpy() if hasattr(sensitive, "detach") else np.asarray(sensitive)
    dataset_manifest = directory_manifest(dataset_dir)

    # Metadata is stored inside the archive rather than in a second JSON file,
    # so copying one split file preserves all semantic checks.
    payload: dict[str, Any] = {
        **arrays,
        "split_schema_version": np.asarray(SPLIT_SCHEMA_VERSION, dtype=np.int64),
        "dataset": np.asarray(dataset),
        "n_nodes": np.asarray(n_nodes, dtype=np.int64),
        "loader_split_seed": np.asarray(LOADER_SPLIT_SEED, dtype=np.int64),
        "dataset_manifest_sha256": np.asarray(dataset_manifest["sha256"]),
        "labels_sha256": np.asarray(array_digest(labels_array)),
        "sensitive_sha256": np.asarray(array_digest(sensitive_array)),
        "split_strategy": np.asarray("canonical loader split; seed 20"),
    }
    np.savez_compressed(output, **payload)
    sidecar = write_sidecar(
        output,
        comments={
            "dataset": dataset,
            "n_nodes": n_nodes,
            "dataset_manifest_sha256": dataset_manifest["sha256"],
            "loader_split_seed": LOADER_SPLIT_SEED,
            "index_digest": split_index_digest(
                arrays["idx_train"], arrays["idx_val"], arrays["idx_test"]
            ),
            "labels_sha256": array_digest(labels_array),
            "sensitive_sha256": array_digest(sensitive_array),
        },
    )

    # Read the bytes back through the same consumer used by train.py.  This
    # catches malformed archives before the file is used in a run.
    _, _, _, checked = load_fixed_split(
        output,
        dataset=dataset,
        n_nodes=n_nodes,
        labels=labels_array,
        sensitive=sensitive_array,
        expected_dataset_sha256=dataset_manifest["sha256"],
        require_hash=True,
        require_metadata=True,
    )
    record = {
        "schema_version": 1,
        "artifact_type": "fixed_split_export",
        "dataset": dataset,
        "data_root": data_root.relative_to(REPO_ROOT).as_posix()
        if data_root.is_relative_to(REPO_ROOT)
        else "external (path omitted)",
        "n_nodes": n_nodes,
        "counts": checked["counts"],
        "loader_split_seed": LOADER_SPLIT_SEED,
        "dataset_manifest_sha256": dataset_manifest["sha256"],
        "labels_sha256": array_digest(labels_array),
        "sensitive_sha256": array_digest(sensitive_array),
        "split_file": output.relative_to(REPO_ROOT).as_posix(),
        "split_file_sha256": checked["sha256"],
        "split_index_digest": checked["index_digest"],
        "sidecar": sidecar.relative_to(REPO_ROOT).as_posix(),
    }
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=PAPER_DATASETS)
    parser.add_argument("--data-root", "--data_root", dest="data_root", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, required=True, help="destination .npz path")
    parser.add_argument("--force", action="store_true", help="allow replacing an existing output file")
    parser.add_argument("--json", action="store_true", help="print the export record as JSON")
    args = parser.parse_args(argv)
    try:
        record = export_split(args.dataset, args.data_root, args.output, force=args.force)
    except (FileNotFoundError, FileExistsError, OSError, ValueError) as error:
        parser.error(str(error))
    if args.json:
        print(json.dumps(record, indent=2, sort_keys=True))
    else:
        print(
            f"Exported {record['dataset']} split: "
            f"train={record['counts']['train']} "
            f"validation={record['counts']['validation']} "
            f"test={record['counts']['test']}"
        )
        print(f"  file: {record['split_file']}")
        print(f"  sha256: {record['split_file_sha256']}")
        print(f"  sidecar: {record['sidecar']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
