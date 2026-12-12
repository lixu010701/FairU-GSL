#!/usr/bin/env python3
"""Generate a perturbed graph copy for Section 6.11 structural noise (RQ5).

The paper perturbs the NBA adjacency with random edge deletion and random edge
addition at {0, 20, 40, 60, 80} percent of |E|, regenerating the perturbation
for each outer seed while both compared methods see the same noisy graph.

This script materializes one noisy dataset copy per (mode, percent, seed)
triple in the exact on-disk format of the source dataset, so the canonical
loader in ``src/fairness_utils.py`` consumes it unchanged::

    python -B scripts/perturb_graph.py \
        --dataset nba --data-root dataset \
        --mode delete --percent 20 --seed 42 \
        --output-root dataset_noisy

    python -B train.py \
        --config configs/examples/grcn_nba.json \
        --data_root dataset_noisy/nba_delete20_seed42 \
        --device cuda:0

``|E|`` is the number of unique undirected loop-free edges parsed from the
source relationship file.  Deletion removes ``round(percent/100 * |E|)``
uniformly chosen edges.  Addition samples the same number of new undirected
pairs uniformly from the non-edges of the node universe (no self-loops, no
duplicates of existing edges in either direction).

The node universe is taken from the dataset's own node table: the ``user_id``
column for the id-mapped datasets (nba, pokec_n, pokec_z) and the row-index
range for the remaining ones.  Perturbation therefore never introduces a node
that the loader does not know.

Every output directory carries a ``perturbation_manifest.json`` with the mode,
percent, seed, edge counts, and SHA-256 of the rewritten relationship file, so
a paired UnGSL/FairU-GSL comparison can verify that both runs consumed byte
identical noisy graphs.  Only NumPy and the standard library are required.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


# relationship file name and node-id policy per dataset
DATASET_SPEC = {
    "nba": {"edges": "nba_relationship.txt", "table": "nba.csv", "id_column": "user_id"},
    "pokec_n": {"edges": "region_job_2_relationship.txt", "table": "region_job_2.csv", "id_column": "user_id"},
    "pokec_z": {"edges": "region_job_relationship.txt", "table": "region_job.csv", "id_column": "user_id"},
    "bailA": {"edges": "bailA_edges.txt", "table": "bailA.csv", "id_column": None},
    "creditA": {"edges": "creditA_edges.txt", "table": "creditA.csv", "id_column": None},
    "germanA": {"edges": "germanA_edges.txt", "table": "germanA.csv", "id_column": None},
    "syn1": {"edges": "syn1_edges.txt", "table": "syn1_feat.csv", "id_column": None},
    "syn2": {"edges": "syn2_edges.txt", "table": "syn2_feat.csv", "id_column": None},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_id_column(csv_path: Path, column: str) -> list[int]:
    """Read one integer column from a CSV using only the standard library."""
    import csv

    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if column not in (reader.fieldnames or []):
            raise ValueError(f"{csv_path} has no column {column!r}")
        return [int(row[column]) for row in reader]


def count_table_rows(csv_path: Path) -> int:
    import csv

    with csv_path.open("r", encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        next(reader, None)  # header
        return sum(1 for row in reader if row)


def load_edge_pairs(path: Path) -> list[tuple[int, int]]:
    """Parse relationship rows into unique undirected loop-free pairs."""
    pairs: set[tuple[int, int]] = set()
    with path.open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            fields = stripped.replace(",", " ").split()
            if len(fields) < 2:
                raise ValueError(f"{path}:{line_number}: expected two columns")
            a, b = int(fields[0]), int(fields[1])
            if a == b:
                continue  # self-loops stay out of the observed edge set
            pairs.add((a, b) if a < b else (b, a))
    if not pairs:
        raise ValueError(f"{path} contains no usable edges")
    return sorted(pairs)


def perturb(dataset: str, data_root: Path, mode: str, percent: float,
            seed: int, output_root: Path) -> Path:
    if dataset not in DATASET_SPEC:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {sorted(DATASET_SPEC)}")
    if not 0.0 <= percent <= 100.0:
        raise ValueError("percent must be in [0, 100]")
    spec = DATASET_SPEC[dataset]
    source_dir = data_root / dataset
    edge_file = source_dir / spec["edges"]
    table_file = source_dir / spec["table"]
    if not edge_file.is_file() or not table_file.is_file():
        raise FileNotFoundError(f"missing {edge_file} or {table_file}")

    edges = load_edge_pairs(edge_file)
    n_edges = len(edges)
    edge_set = set(edges)

    if spec["id_column"]:
        node_ids: list[int] = read_id_column(table_file, spec["id_column"])
    else:
        node_ids = list(range(count_table_rows(table_file)))
    if len(node_ids) < 2:
        raise ValueError(f"{table_file} yields fewer than two nodes")

    rng = np.random.default_rng(seed)
    n_changed = int(round(percent / 100.0 * n_edges))

    if mode == "delete":
        order = rng.permutation(n_edges)
        removed = {edges[i] for i in order[:n_changed]}
        new_edges = sorted(edge_set - removed)
        added: list[tuple[int, int]] = []
    else:  # add
        node_array = np.asarray(node_ids, dtype=np.int64)
        added_set: set[tuple[int, int]] = set()
        # Batch sampling keeps the loop bounded; collisions are resampled.
        while len(added_set) < n_changed:
            want = n_changed - len(added_set)
            batch = max(4 * want, 1024)
            left = node_array[rng.integers(0, len(node_array), size=batch)]
            right = node_array[rng.integers(0, len(node_array), size=batch)]
            for a_raw, b_raw in zip(left.tolist(), right.tolist()):
                if a_raw == b_raw:
                    continue
                pair = (a_raw, b_raw) if a_raw < b_raw else (b_raw, a_raw)
                if pair in edge_set or pair in added_set:
                    continue
                added_set.add(pair)
                if len(added_set) == n_changed:
                    break
        added = sorted(added_set)
        new_edges = sorted(edge_set | added_set)

    tag = f"{dataset}_{mode}{int(percent)}_seed{seed}"
    target_dir = output_root / tag / dataset
    if target_dir.exists():
        raise FileExistsError(
            f"{target_dir} already exists; remove it explicitly to regenerate"
        )
    shutil.copytree(source_dir, target_dir)

    target_edges = target_dir / spec["edges"]
    with target_edges.open("w", encoding="utf-8", newline="\n") as stream:
        for a, b in new_edges:
            stream.write(f"{a}\t{b}\n")

    manifest = {
        "schema_version": 1,
        "artifact_type": "perturbed_graph_dataset",
        "paper_section": "DASFAA Section 6.11 (RQ5) robustness to structural noise",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": dataset,
        "mode": mode,
        "percent": percent,
        "seed": seed,
        "edge_count_convention": "unique undirected loop-free pairs parsed from the source relationship file",
        "source_edges": n_edges,
        "removed_edges": n_changed if mode == "delete" else 0,
        "added_edges": len(added),
        "final_edges": len(new_edges),
        "relationship_file": spec["edges"],
        "relationship_sha256": sha256_file(target_edges),
        "source_relationship_sha256": sha256_file(edge_file),
        "usage": (
            f"point --data_root at {output_root.as_posix()}/{tag} and keep "
            f"--dataset {dataset}; use the identical directory for the paired "
            "UnGSL and FairU-GSL runs so both methods see the same noisy graph"
        ),
    }
    manifest_path = output_root / tag / "perturbation_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"[{tag}] mode={mode} percent={percent} seed={seed}")
    print(f"  source |E|={n_edges}  final |E|={len(new_edges)} "
          f"(removed={manifest['removed_edges']}, added={manifest['added_edges']})")
    print(f"  wrote {target_dir}")
    print(f"  manifest {manifest_path}")
    return output_root / tag


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", required=True, choices=sorted(DATASET_SPEC))
    parser.add_argument("--data-root", type=Path, default=Path("dataset"))
    parser.add_argument("--mode", required=True, choices=["delete", "add"])
    parser.add_argument("--percent", type=float, required=True,
                        help="noise level as a percentage of |E|; the paper uses {0,20,40,60,80}")
    parser.add_argument("--seed", type=int, required=True,
                        help="perturbation seed; use the outer run seed so each run regenerates its own graph")
    parser.add_argument("--output-root", type=Path, default=Path("dataset_noisy"))
    args = parser.parse_args(argv)
    perturb(args.dataset, args.data_root, args.mode, args.percent,
            args.seed, args.output_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
