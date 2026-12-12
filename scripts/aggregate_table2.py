#!/usr/bin/env python3
"""Convert frozen Table 2 result JSON files to Section 6.4 raw-input CSV.

The training writer stores one result document per invocation with five nested
run records.  This utility extracts those records, checks that every file is a
test-evaluated five-run result, and emits the long schema consumed by
``analyze_table3.py``.  It never invents seed values or reconstructs them from
mean/std summaries.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


METRICS = ("acc", "auc", "f1", "sp", "eo")


def load(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path} is not a JSON object")
    return value


def infer_method(payload: dict[str, Any], override: str | None) -> str:
    if override:
        key = override.lower().replace("_", "-")
        if key in {"fairu", "fairu-gsl", "ours"}:
            return "FairU-GSL"
        if key in {"ungsl", "un-gsl", "baseline"}:
            return "UnGSL"
        raise ValueError("--method must be UnGSL or FairU-GSL")
    config = payload.get("config", {})
    if not isinstance(config, dict):
        raise ValueError("result has no config object; pass --method")
    # Explicit metadata is preferred when a future writer provides it.
    metadata = payload.get("metadata", {})
    if isinstance(metadata, dict) and metadata.get("method") in {"UnGSL", "FairU-GSL"}:
        return metadata["method"]
    # This inference is only a convenience.  It is recorded in the output and
    # should be reviewed against the resolved config before statistical use.
    fair_keys = ("fair_alpha_sp", "fair_alpha_eo", "fair_alpha_struct")
    fair_active = any(float(config.get(key, 0.0) or 0.0) != 0.0 for key in fair_keys)
    fair_active = (
        fair_active
        or bool(config.get("use_phi", False))
        or bool(config.get("use_sfs", config.get("use_fairdrop", False)))
    )
    fair_active = fair_active or float(config.get("delta_eps", 0.0) or 0.0) != 0.0
    return "FairU-GSL" if fair_active else "UnGSL"


def extract(path: Path, override_method: str | None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = load(path)
    if payload.get("schema_version") != 2:
        raise ValueError(f"{path} is not a schema-v2 result")
    metadata = payload.get("metadata", {})
    config = payload.get("config", {})
    runs = payload.get("runs")
    if not isinstance(metadata, dict) or not isinstance(config, dict) or not isinstance(runs, list):
        raise ValueError(f"{path} has incomplete result schema")
    if metadata.get("evaluation_split") != "test":
        raise ValueError(f"{path} is not a final test result (evaluation_split != test)")
    if len(runs) != 5:
        raise ValueError(f"{path} has {len(runs)} runs; Table 2 requires five")
    dataset = str(config.get("dataset", "")).strip()
    backbone = str(config.get("backbone", "")).strip().upper()
    if not dataset or not backbone:
        raise ValueError(f"{path} config lacks dataset/backbone")
    method = infer_method(payload, override_method)
    rows: list[dict[str, Any]] = []
    for index, run in enumerate(runs, start=1):
        if not isinstance(run, dict):
            raise ValueError(f"{path} run {index} is not an object")
        seed = run.get("seed")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ValueError(f"{path} run {index} has no integer seed")
        for metric in METRICS:
            value = run.get(metric)
            try:
                numeric = float(value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"{path} run {index} metric {metric} is invalid") from error
            rows.append({
                "dataset": dataset,
                "backbone": backbone,
                "metric": metric,
                "method": method,
                "seed": seed,
                "value": numeric,
            })
    source = payload.get("provenance", {}).get("source", {})
    return rows, {
        "path": path.as_posix(),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "dataset": dataset,
        "backbone": backbone,
        "method": method,
        "config_sha256": metadata.get("config_sha256"),
        "source_sha256": source.get("sha256") if isinstance(source, dict) else None,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True, help="result JSON; repeat for all Table 2 cells")
    parser.add_argument("--input-dir", type=Path, help="recursively discover result JSON files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--provenance-output", type=Path)
    parser.add_argument("--method", help="override/inject method for all input files")
    args = parser.parse_args(argv)
    paths = list(args.input)
    if args.input_dir:
        paths.extend(sorted(args.input_dir.rglob("*.json")))
    paths = list(dict.fromkeys(paths))
    if not paths:
        parser.error("no input result files")
    all_rows: list[dict[str, Any]] = []
    sources: list[dict[str, Any]] = []
    seen_groups: set[tuple[str, str, str]] = set()
    try:
        for path in paths:
            rows, source = extract(path, args.method)
            group = (source["dataset"], source["backbone"], source["method"])
            if group in seen_groups:
                raise ValueError(f"duplicate result group {group}; do not mix configs")
            seen_groups.add(group)
            all_rows.extend(rows)
            sources.append(source)
    except (OSError, ValueError) as error:
        print(f"Table 2 aggregation failed: {error}", file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("dataset", "backbone", "metric", "method", "seed", "value"))
        writer.writeheader()
        writer.writerows(all_rows)
    if args.provenance_output:
        args.provenance_output.parent.mkdir(parents=True, exist_ok=True)
        args.provenance_output.write_text(
            json.dumps({
                "schema_version": 1,
                "source_count": len(sources),
                "row_count": len(all_rows),
                "sources": sources,
                "note": "Method inference is heuristic unless --method or result metadata.method was supplied; review before Section 6.4 analysis.",
            }, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    print(f"Wrote {len(all_rows)} rows from {len(sources)} result files to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
