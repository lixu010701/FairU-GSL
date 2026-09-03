#!/usr/bin/env python3
"""Summarize the eight datasets bundled with the FairU-GSL artifact.

The script intentionally uses only the Python standard library. It mirrors the
dataset-level mappings and split-count rules in ``src/fairness_utils.py`` while
keeping raw relationship rows distinct from the loop-free observed adjacency
returned by the loaders and the explicit self-looped compatibility view.

Run from the repository root:

    python scripts/summarize_datasets.py
    python scripts/summarize_datasets.py --json
    python scripts/summarize_datasets.py --check
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    directory: str
    feature_file: str
    edge_file: str
    table1_edges: int
    label_column: str | None = None
    sensitive_column: str | None = None
    excluded_feature_columns: tuple[str, ...] = ()
    node_id_column: str | None = None
    label_file: str | None = None
    sensitive_file: str | None = None
    label_mode: str = "binary"
    sensitive_mode: str = "binary"
    split_mode: str = "half"
    label_number: int | None = None


@dataclass(frozen=True)
class DatasetStats:
    dataset: str
    nodes: int
    features: int
    raw_relation_rows: int
    unique_undirected_nonself_edges: int
    loader_adjacency_nnz: int
    compatibility_adjacency_nnz: int
    table1_edge_equivalent: int
    paper_table1_edges: int
    table1_match: bool
    invalid_relationship_rows: int
    label_0: int
    label_1: int
    unlabeled_minus_1: int
    sensitive_group_0: int
    sensitive_group_1: int
    train: int
    validation: int
    test: int
    unused_labeled: int
    sensitive_in_features: bool


SPECS = (
    DatasetSpec(
        name="NBA",
        directory="nba",
        feature_file="nba.csv",
        edge_file="nba_relationship.txt",
        table1_edges=10_822,
        label_column="SALARY",
        sensitive_column="country",
        excluded_feature_columns=("user_id", "SALARY", "country"),
        node_id_column="user_id",
        label_mode="greater_than_one_to_one",
        sensitive_mode="positive_to_one",
        split_mode="nba",
        label_number=100,
    ),
    DatasetSpec(
        name="BailA",
        directory="bailA",
        feature_file="bailA.csv",
        edge_file="bailA_edges.txt",
        table1_edges=325_308,
        label_column="RECID",
        sensitive_column="WHITE",
        excluded_feature_columns=("RECID", "WHITE"),
        label_number=1_000,
    ),
    DatasetSpec(
        name="CreditA",
        directory="creditA",
        feature_file="creditA.csv",
        edge_file="creditA_edges.txt",
        table1_edges=1_136_858,
        label_column="NoDefaultNextMonth",
        sensitive_column="Age",
        excluded_feature_columns=("NoDefaultNextMonth", "Single", "Age"),
        label_number=1_000,
    ),
    DatasetSpec(
        name="GermanA",
        directory="germanA",
        feature_file="germanA.csv",
        edge_file="germanA_edges.txt",
        table1_edges=20_742,
        label_column="GoodCustomer",
        sensitive_column="Gender",
        excluded_feature_columns=(
            "GoodCustomer",
            "Gender",
            "PurposeOfLoan",
            "OtherLoansAtStore",
        ),
        label_mode="minus_one_to_zero",
        sensitive_mode="gender",
        label_number=1_000,
    ),
    DatasetSpec(
        name="Pokec_n",
        directory="pokec_n",
        feature_file="region_job_2.csv",
        edge_file="region_job_2_relationship.txt",
        table1_edges=550_331,
        label_column="I_am_working_in_field",
        sensitive_column="region",
        excluded_feature_columns=("user_id", "region", "I_am_working_in_field"),
        node_id_column="user_id",
        label_mode="greater_than_one_to_one",
        sensitive_mode="positive_to_one",
        label_number=500,
    ),
    DatasetSpec(
        name="Pokec_z",
        directory="pokec_z",
        feature_file="region_job.csv",
        edge_file="region_job_relationship.txt",
        table1_edges=651_856,
        label_column="I_am_working_in_field",
        sensitive_column="region",
        excluded_feature_columns=("user_id", "region", "I_am_working_in_field"),
        node_id_column="user_id",
        label_mode="greater_than_one_to_one",
        sensitive_mode="positive_to_one",
        label_number=500,
    ),
    DatasetSpec(
        name="Syn-1",
        directory="syn1",
        feature_file="syn1_feat.csv",
        edge_file="syn1_edges.txt",
        table1_edges=36_863,
        label_file="syn1_label.txt",
        sensitive_file="syn1_sens.txt",
        split_mode="synthetic",
    ),
    DatasetSpec(
        name="Syn-2",
        directory="syn2",
        feature_file="syn2_feat.csv",
        edge_file="syn2_edges.txt",
        table1_edges=47_449,
        label_file="syn2_label.txt",
        sensitive_file="syn2_sens.txt",
        split_mode="synthetic",
    ),
)

EXPECTED_STATS = {
    "NBA": {
        "nodes": 403, "features": 95, "raw_relation_rows": 16_570,
        "loader_adjacency_nnz": 21_242, "compatibility_adjacency_nnz": 21_645,
        "label_0": 154, "label_1": 159,
        "unlabeled_minus_1": 90, "sensitive_group_0": 296,
        "sensitive_group_1": 107, "train": 61, "validation": 110,
        "test": 142, "unused_labeled": 0, "sensitive_in_features": False,
    },
    "BailA": {
        "nodes": 18_876, "features": 17, "raw_relation_rows": 315_870,
        "loader_adjacency_nnz": 631_740, "compatibility_adjacency_nnz": 650_616,
        "label_0": 11_772, "label_1": 7_104,
        "unlabeled_minus_1": 0, "sensitive_group_0": 9_317,
        "sensitive_group_1": 9_559, "train": 1_000, "validation": 4_719,
        "test": 4_719, "unused_labeled": 8_438, "sensitive_in_features": False,
    },
    "CreditA": {
        "nodes": 30_000, "features": 12, "raw_relation_rows": 1_121_858,
        "loader_adjacency_nnz": 2_243_716, "compatibility_adjacency_nnz": 2_273_716,
        "label_0": 6_636, "label_1": 23_364,
        "unlabeled_minus_1": 0, "sensitive_group_0": 27_315,
        "sensitive_group_1": 2_685, "train": 1_000, "validation": 7_500,
        "test": 7_500, "unused_labeled": 14_000, "sensitive_in_features": False,
    },
    "GermanA": {
        "nodes": 1_000, "features": 26, "raw_relation_rows": 20_242,
        "loader_adjacency_nnz": 40_484, "compatibility_adjacency_nnz": 41_484,
        "label_0": 300, "label_1": 700,
        "unlabeled_minus_1": 0, "sensitive_group_0": 690,
        "sensitive_group_1": 310, "train": 500, "validation": 250,
        "test": 250, "unused_labeled": 0, "sensitive_in_features": False,
    },
    "Pokec_n": {
        "nodes": 66_569, "features": 265, "raw_relation_rows": 729_129,
        "loader_adjacency_nnz": 1_034_094, "compatibility_adjacency_nnz": 1_100_663,
        "label_0": 4_510, "label_1": 4_287,
        "unlabeled_minus_1": 57_772, "sensitive_group_0": 47_338,
        "sensitive_group_1": 19_231, "train": 500, "validation": 2_199,
        "test": 2_200, "unused_labeled": 3_898, "sensitive_in_features": False,
    },
    "Pokec_z": {
        "nodes": 67_796, "features": 276, "raw_relation_rows": 882_765,
        "loader_adjacency_nnz": 1_235_916, "compatibility_adjacency_nnz": 1_303_712,
        "label_0": 4_764, "label_1": 5_498,
        "unlabeled_minus_1": 57_534, "sensitive_group_0": 43_962,
        "sensitive_group_1": 23_834, "train": 500, "validation": 2_565,
        "test": 2_566, "unused_labeled": 4_631, "sensitive_in_features": False,
    },
    "Syn-1": {
        "nodes": 5_000, "features": 48, "raw_relation_rows": 68_726,
        "loader_adjacency_nnz": 68_726, "compatibility_adjacency_nnz": 73_726,
        "label_0": 2_457, "label_1": 2_543,
        "unlabeled_minus_1": 0, "sensitive_group_0": 2_462,
        "sensitive_group_1": 2_538, "train": 3_000, "validation": 1_000,
        "test": 1_000, "unused_labeled": 0, "sensitive_in_features": False,
    },
    "Syn-2": {
        "nodes": 5_000, "features": 48, "raw_relation_rows": 89_898,
        "loader_adjacency_nnz": 89_898, "compatibility_adjacency_nnz": 94_898,
        "label_0": 2_486, "label_1": 2_514,
        "unlabeled_minus_1": 0, "sensitive_group_0": 2_462,
        "sensitive_group_1": 2_538, "train": 3_000, "validation": 1_000,
        "test": 1_000, "unused_labeled": 0, "sensitive_in_features": False,
    },
}


def parse_integer(value: str) -> int:
    """Parse integer-valued CSV fields, including strings such as ``1.0``."""

    return int(float(value.strip()))


def map_label(raw_value: str, mode: str) -> int:
    value = parse_integer(raw_value)
    if mode == "minus_one_to_zero" and value == -1:
        return 0
    if mode == "greater_than_one_to_one" and value > 1:
        return 1
    return value


def map_sensitive(raw_value: str, mode: str) -> int:
    value = raw_value.strip()
    if mode == "gender":
        mapping = {"Male": 0, "Female": 1}
        if value not in mapping:
            raise ValueError(f"Unexpected Gender value: {value!r}")
        return mapping[value]

    numeric = parse_integer(value)
    if mode == "positive_to_one":
        return 1 if numeric > 0 else 0
    return numeric


def require_column(header: list[str], column: str, path: Path) -> int:
    try:
        return header.index(column)
    except ValueError as exc:
        raise ValueError(f"Column {column!r} is missing from {path}") from exc


def read_csv_nodes(
    spec: DatasetSpec, dataset_dir: Path
) -> tuple[int, int, Counter[int], Counter[int], dict[int, int] | None, bool]:
    path = dataset_dir / spec.feature_file
    labels: Counter[int] = Counter()
    sensitive: Counter[int] = Counter()
    node_id_to_row: dict[int, int] | None = {} if spec.node_id_column else None

    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        try:
            header = next(reader)
        except StopIteration as exc:
            raise ValueError(f"Empty CSV file: {path}") from exc
        if len(set(header)) != len(header):
            raise ValueError(f"Duplicate CSV column names in {path}")

        if spec.label_column is None or spec.sensitive_column is None:
            raise ValueError(f"Missing schema metadata for {spec.name}")

        label_index = require_column(header, spec.label_column, path)
        sensitive_index = require_column(header, spec.sensitive_column, path)
        node_id_index = (
            require_column(header, spec.node_id_column, path)
            if spec.node_id_column
            else None
        )
        excluded = set(spec.excluded_feature_columns)
        feature_indices = [
            index for index, column in enumerate(header) if column not in excluded
        ]
        feature_count = sum(column not in excluded for column in header)
        sensitive_in_features = spec.sensitive_column not in excluded

        node_count = 0
        for row_number, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != len(header):
                raise ValueError(
                    f"{path}:{row_number} has {len(row)} fields; expected {len(header)}"
                )

            labels[map_label(row[label_index], spec.label_mode)] += 1
            sensitive[map_sensitive(row[sensitive_index], spec.sensitive_mode)] += 1
            for feature_index in feature_indices:
                if feature_index == sensitive_index:
                    feature_value = float(
                        map_sensitive(row[feature_index], spec.sensitive_mode)
                    )
                else:
                    try:
                        feature_value = float(row[feature_index])
                    except ValueError as exc:
                        raise ValueError(
                            f"Non-numeric feature at {path}:{row_number}, "
                            f"column {header[feature_index]!r}"
                        ) from exc
                if not math.isfinite(feature_value):
                    raise ValueError(
                        f"Non-finite feature at {path}:{row_number}, "
                        f"column {header[feature_index]!r}"
                    )

            if node_id_to_row is not None and node_id_index is not None:
                node_id = parse_integer(row[node_id_index])
                if node_id in node_id_to_row:
                    raise ValueError(f"Duplicate node id {node_id} in {path}")
                node_id_to_row[node_id] = node_count
            node_count += 1

    return (
        node_count,
        feature_count,
        labels,
        sensitive,
        node_id_to_row,
        sensitive_in_features,
    )


def read_integer_lines(path: Path, mapper: Callable[[str], int]) -> Counter[int]:
    values: Counter[int] = Counter()
    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            value = line.strip()
            if not value:
                continue
            try:
                values[mapper(value)] += 1
            except ValueError as exc:
                raise ValueError(f"Invalid value at {path}:{line_number}") from exc
    return values


def read_synthetic_nodes(
    spec: DatasetSpec, dataset_dir: Path
) -> tuple[int, int, Counter[int], Counter[int], None, bool]:
    feature_path = dataset_dir / spec.feature_file
    node_count = 0
    feature_count: int | None = None

    with feature_path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row_number, row in enumerate(csv.reader(handle), start=1):
            if not row:
                continue
            if feature_count is None:
                feature_count = len(row)
            elif len(row) != feature_count:
                raise ValueError(
                    f"{feature_path}:{row_number} has {len(row)} fields; "
                    f"expected {feature_count}"
                )
            for column_number, raw_value in enumerate(row, start=1):
                try:
                    feature_value = float(raw_value)
                except ValueError as exc:
                    raise ValueError(
                        f"Non-numeric feature at {feature_path}:{row_number}, "
                        f"column {column_number}"
                    ) from exc
                if not math.isfinite(feature_value):
                    raise ValueError(
                        f"Non-finite feature at {feature_path}:{row_number}, "
                        f"column {column_number}"
                    )
            node_count += 1

    if feature_count is None or spec.label_file is None or spec.sensitive_file is None:
        raise ValueError(f"Incomplete synthetic dataset: {spec.name}")

    labels = read_integer_lines(dataset_dir / spec.label_file, parse_integer)
    sensitive = read_integer_lines(dataset_dir / spec.sensitive_file, parse_integer)
    if sum(labels.values()) != node_count or sum(sensitive.values()) != node_count:
        raise ValueError(
            f"Feature, label, and sensitive row counts differ for {spec.name}"
        )

    return node_count, feature_count, labels, sensitive, None, False


def parse_edge(line: str, path: Path, line_number: int) -> tuple[int, int]:
    fields = line.replace(",", " ").split()
    if len(fields) != 2:
        raise ValueError(f"Expected two edge endpoints at {path}:{line_number}")
    return parse_integer(fields[0]), parse_integer(fields[1])


def read_edges(
    path: Path, node_count: int, node_id_to_row: dict[int, int] | None
) -> tuple[int, int, int, int, int, int]:
    raw_rows = 0
    invalid_rows = 0
    undirected_nonself: set[int] = set()

    with path.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw_rows += 1
            raw_u, raw_v = parse_edge(line, path, line_number)

            if node_id_to_row is None:
                u, v = raw_u, raw_v
                valid = 0 <= u < node_count and 0 <= v < node_count
            else:
                u = node_id_to_row.get(raw_u, -1)
                v = node_id_to_row.get(raw_v, -1)
                valid = u >= 0 and v >= 0

            if not valid:
                invalid_rows += 1
                continue
            if u == v:
                continue
            if u > v:
                u, v = v, u
            undirected_nonself.add(u * node_count + v)

    unique_edges = len(undirected_nonself)
    # The scientific loader boundary is the loop-free observed adjacency A.
    # The compatibility helper adds exactly one unit diagonal per node. The
    # manuscript's Table 1 edge convention counts that compatibility view.
    observed_nnz = 2 * unique_edges
    compatibility_nnz = observed_nnz + node_count
    table1_equivalent = compatibility_nnz // 2
    return (
        raw_rows,
        unique_edges,
        observed_nnz,
        compatibility_nnz,
        table1_equivalent,
        invalid_rows,
    )


def split_counts(
    spec: DatasetSpec, labels: Counter[int]
) -> tuple[int, int, int, int]:
    class_0 = labels[0]
    class_1 = labels[1]

    if spec.split_mode == "synthetic":
        total = sum(labels.values())
        train = int(total * 0.60)
        validation_end = int(total * 0.80)
        validation = validation_end - train
        test = total - validation_end
    elif spec.split_mode == "nba":
        if spec.label_number is None:
            raise ValueError("NBA split requires label_number")
        per_class_cap = spec.label_number // 2
        train = sum(
            min(int(0.20 * count), per_class_cap)
            for count in (class_0, class_1)
        )
        validation = sum(
            int(0.55 * count) - int(0.20 * count)
            for count in (class_0, class_1)
        )
        test = sum(count - int(0.55 * count) for count in (class_0, class_1))
    else:
        if spec.label_number is None:
            raise ValueError(f"{spec.name} split requires label_number")
        per_class_cap = spec.label_number // 2
        train = sum(
            min(int(0.50 * count), per_class_cap)
            for count in (class_0, class_1)
        )
        validation = sum(
            int(0.75 * count) - int(0.50 * count)
            for count in (class_0, class_1)
        )
        test = sum(count - int(0.75 * count) for count in (class_0, class_1))

    unused_labeled = class_0 + class_1 - train - validation - test
    return train, validation, test, unused_labeled


def summarize_dataset(spec: DatasetSpec, data_root: Path) -> DatasetStats:
    dataset_dir = data_root / spec.directory
    if spec.label_file:
        node_data = read_synthetic_nodes(spec, dataset_dir)
    else:
        node_data = read_csv_nodes(spec, dataset_dir)

    (
        nodes,
        features,
        labels,
        sensitive,
        node_id_to_row,
        sensitive_in_features,
    ) = node_data

    unexpected_labels = set(labels) - {-1, 0, 1}
    unexpected_groups = set(sensitive) - {0, 1}
    if unexpected_labels:
        raise ValueError(f"Unexpected mapped labels for {spec.name}: {unexpected_labels}")
    if unexpected_groups:
        raise ValueError(
            f"Unexpected mapped sensitive groups for {spec.name}: {unexpected_groups}"
        )

    (
        raw_rows,
        unique_edges,
        observed_nnz,
        compatibility_nnz,
        table1_equivalent,
        invalid_rows,
    ) = read_edges(dataset_dir / spec.edge_file, nodes, node_id_to_row)
    train, validation, test, unused_labeled = split_counts(spec, labels)

    return DatasetStats(
        dataset=spec.name,
        nodes=nodes,
        features=features,
        raw_relation_rows=raw_rows,
        unique_undirected_nonself_edges=unique_edges,
        loader_adjacency_nnz=observed_nnz,
        compatibility_adjacency_nnz=compatibility_nnz,
        table1_edge_equivalent=table1_equivalent,
        paper_table1_edges=spec.table1_edges,
        table1_match=table1_equivalent == spec.table1_edges,
        invalid_relationship_rows=invalid_rows,
        label_0=labels[0],
        label_1=labels[1],
        unlabeled_minus_1=labels[-1],
        sensitive_group_0=sensitive[0],
        sensitive_group_1=sensitive[1],
        train=train,
        validation=validation,
        test=test,
        unused_labeled=unused_labeled,
        sensitive_in_features=sensitive_in_features,
    )


def format_table(stats: Iterable[DatasetStats]) -> str:
    headers = (
        "Dataset",
        "N",
        "PredictorF",
        "RawRows",
        "ObservedNNZ",
        "CompatNNZ",
        "Table1Edges",
        "y=0",
        "y=1",
        "y=-1",
        "g=0",
        "g=1",
        "Train/Val/Test",
        "SensInX",
    )
    rows = []
    for item in stats:
        rows.append(
            (
                item.dataset,
                f"{item.nodes:,}",
                f"{item.features:,}",
                f"{item.raw_relation_rows:,}",
                f"{item.loader_adjacency_nnz:,}",
                f"{item.compatibility_adjacency_nnz:,}",
                f"{item.paper_table1_edges:,}",
                f"{item.label_0:,}",
                f"{item.label_1:,}",
                f"{item.unlabeled_minus_1:,}",
                f"{item.sensitive_group_0:,}",
                f"{item.sensitive_group_1:,}",
                f"{item.train:,}/{item.validation:,}/{item.test:,}",
                "yes" if item.sensitive_in_features else "no",
            )
        )

    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows))
        for index in range(len(headers))
    ]

    def render(row: tuple[str, ...]) -> str:
        return "  ".join(value.rjust(widths[index]) for index, value in enumerate(row))

    separator = "  ".join("-" * width for width in widths)
    return "\n".join((render(headers), separator, *(render(row) for row in rows)))


def expected_stat_mismatches(stats: Iterable[DatasetStats]) -> list[str]:
    mismatches = []
    for item in stats:
        actual = asdict(item)
        for field, expected in EXPECTED_STATS[item.dataset].items():
            if actual[field] != expected:
                mismatches.append(
                    f"{item.dataset}.{field}: expected {expected!r}, "
                    f"observed {actual[field]!r}"
                )
    return mismatches


def build_parser() -> argparse.ArgumentParser:
    repository_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Summarize bundled FairU-GSL dataset files without third-party packages."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=repository_root / "dataset",
        help="Dataset directory (default: <repository>/dataset).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of the text table.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Exit nonzero on schema/value errors, invalid edges, or drift from "
            "the checked-in dataset statistics."
        ),
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    data_root = args.data_root.resolve()
    if not data_root.is_dir():
        print(f"Dataset root does not exist: {data_root}", file=sys.stderr)
        return 2

    try:
        stats = [summarize_dataset(spec, data_root) for spec in SPECS]
    except (OSError, ValueError) as exc:
        print(f"Dataset audit failed: {exc}", file=sys.stderr)
        return 2

    if args.json:
        json.dump([asdict(item) for item in stats], sys.stdout, indent=2)
        print()
    else:
        print(format_table(stats))
        print()
        print("RawRows counts non-empty relationship-file rows.")
        print("ObservedNNZ counts nonzeros after symmetrization in loop-free observed A.")
        print("CompatNNZ counts add_self_loops(A), exactly ObservedNNZ + N.")
        print("Table1Edges is floor(CompatNNZ / 2), not a raw line count.")
        print("N(B) adds one identity entry per node at message-passing time.")
        print("Split construction uses the fixed loader seed 20; counts do not depend on it.")

    mismatches = [item for item in stats if not item.table1_match]
    invalid = [item for item in stats if item.invalid_relationship_rows]
    stat_mismatches = expected_stat_mismatches(stats)
    for item in mismatches:
        print(
            f"Table 1 mismatch for {item.dataset}: "
            f"derived {item.table1_edge_equivalent:,}, "
            f"paper {item.paper_table1_edges:,} (derived from the compatibility "
            "self-loop view)",
            file=sys.stderr,
        )
    for item in invalid:
        print(
            f"Unmapped or out-of-range relationship rows for {item.dataset}: "
            f"{item.invalid_relationship_rows:,}",
            file=sys.stderr,
        )
    for mismatch in stat_mismatches:
        print(f"Dataset statistic mismatch: {mismatch}", file=sys.stderr)

    if args.check and (mismatches or invalid or stat_mismatches):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
