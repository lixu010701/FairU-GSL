#!/usr/bin/env python3
"""Recompute the Section 6.4 paired Wilcoxon/Holm analysis.

The filename is retained for compatibility with the earlier repository, but the
DASFAA Table 3 is the controlled beta* comparison; this statistical analysis
belongs to Section 6.4.  The manuscript reports one observation per feasible
dataset/backbone pair.  A
row in the input may either already contain the five-seed mean, or contain a
``seed`` column; in the latter case this script averages the seeds *within a
pair and method* before constructing the 43 paired observations.  This avoids
the common (and invalid) practice of treating five runs as independent pairs.

The input is deliberately plain CSV/JSON so it can be inspected without the
training dependencies.  Values are percentage points.  FairU-GSL is oriented
as the improvement: larger is better for ACC/AUC/F1 and smaller is better for
SP/EO.  Thus a positive ``change`` always means an improvement.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


METRICS = ("acc", "auc", "f1", "sp", "eo")
UTILITY_METRICS = frozenset(("acc", "auc", "f1"))
DEFAULT_EXPECTED_PAIRS = 43
DEFAULT_EXPECTED_SEEDS = 5
METRIC_ALIASES = {
    "acc": "acc",
    "accuracy": "acc",
    "auc": "auc",
    "f1": "f1",
    "macro_f1": "f1",
    "macrof1": "f1",
    "sp": "sp",
    "deltasp": "sp",
    "delta_sp": "sp",
    "delta-sp": "sp",
    "eo": "eo",
    "deltaeo": "eo",
    "delta_eo": "eo",
    "delta-eo": "eo",
    "Δsp": "sp",
    "Δeo": "eo",
}
METHOD_ALIASES = {
    "ungsl": "ungsl",
    "un-gsl": "ungsl",
    "baseline": "ungsl",
    "fairu": "fairu",
    "fairu-gsl": "fairu",
    "ours": "fairu",
}


def canonical_metric(value: Any) -> str:
    raw = str(value).strip()
    key = raw.lower().replace(" ", "_")
    key = key.replace("δ", "delta").replace("Δ", "delta")
    key = key.replace("_", "_")
    if key in METRIC_ALIASES:
        return METRIC_ALIASES[key]
    raise ValueError(
        f"unknown metric {value!r}; expected one of {', '.join(METRICS)}"
    )


def canonical_method(value: Any) -> str:
    key = str(value).strip().lower().replace("_", "-")
    if key in METHOD_ALIASES:
        return METHOD_ALIASES[key]
    raise ValueError("method must be UnGSL/baseline or FairU-GSL/Ours")


def number(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} is boolean, not a number")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} is not numeric: {value!r}") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} is not finite")
    return result


def load_rows(path: Path) -> list[dict[str, Any]]:
    """Load either a CSV file or a JSON object containing ``rows``."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            return [dict(row) for row in csv.DictReader(stream)]
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if isinstance(payload, list):
        rows = payload
    elif isinstance(payload, dict) and isinstance(payload.get("rows"), list):
        rows = payload["rows"]
    else:
        raise ValueError("JSON input must be a list or an object with a 'rows' list")
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError("every input row must be an object")
    return rows


def expand_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Normalize wide and long input rows to pair/method/metric/value records."""
    normalized: list[dict[str, Any]] = []
    for index, raw in enumerate(rows, start=1):
        dataset = str(raw.get("dataset", "")).strip()
        backbone = str(raw.get("backbone", "")).strip().upper()
        if not dataset or not backbone:
            raise ValueError(f"row {index} needs dataset and backbone")
        pair = str(raw.get("pair", f"{dataset}__{backbone}")).strip()
        seed = raw.get("seed")
        if seed in (None, ""):
            seed_value: int | None = None
        else:
            try:
                seed_value = int(seed)
            except (TypeError, ValueError) as error:
                raise ValueError(f"row {index} has invalid seed {seed!r}") from error

        # Long form: method/value/metric.  Wide form has ungsl/fairu columns
        # and one metric per row.  A wide row may also contain metric columns
        # (acc_ungsl, acc_fairu, ...), which is convenient for exported logs.
        if raw.get("method") not in (None, "") and raw.get("value") not in (None, ""):
            metric = canonical_metric(raw.get("metric"))
            method = canonical_method(raw.get("method"))
            normalized.append({
                "pair": pair,
                "dataset": dataset,
                "backbone": backbone,
                "seed": seed_value,
                "metric": metric,
                "method": method,
                "value": number(raw.get("value"), f"row {index} value"),
            })
            continue

        metric_raw = raw.get("metric")
        if metric_raw not in (None, ""):
            metric = canonical_metric(metric_raw)
            found = False
            for raw_method, method in (("ungsl", "ungsl"), ("fairu", "fairu")):
                if raw.get(raw_method) not in (None, ""):
                    normalized.append({
                        "pair": pair,
                        "dataset": dataset,
                        "backbone": backbone,
                        "seed": seed_value,
                        "metric": metric,
                        "method": method,
                        "value": number(raw[raw_method], f"row {index} {raw_method}"),
                    })
                    found = True
            if not found:
                raise ValueError(f"row {index} has neither ungsl nor fairu value")
            continue

        # Wide metric form, e.g. ``acc_ungsl,acc_fairu``.
        for raw_metric in METRICS:
            for suffix, method in (("ungsl", "ungsl"), ("fairu", "fairu")):
                key = f"{raw_metric}_{suffix}"
                if raw.get(key) in (None, ""):
                    continue
                normalized.append({
                    "pair": pair,
                    "dataset": dataset,
                    "backbone": backbone,
                    "seed": seed_value,
                    "metric": raw_metric,
                    "method": method,
                    "value": number(raw[key], f"row {index} {key}"),
                })
        if not any(item["pair"] == pair and item["seed"] == seed_value for item in normalized):
            raise ValueError(
                f"row {index} has no recognized metric columns; use metric/value "
                "or metric/ungsl/fairu CSV columns"
            )
    return normalized


def paired_changes(
    records: list[dict[str, Any]],
    expected_pairs: int | None,
    expected_seeds: int | None = DEFAULT_EXPECTED_SEEDS,
) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Aggregate matched seeds and return oriented FairU-minus-UnGSL changes.

    A seedless row is accepted only as an explicitly unauditable pair mean.  If
    seed IDs are present, every pair/method/metric must use the same complete
    seed set (five seeds by default).
    """
    values: dict[tuple[str, str, str, int | None], float] = {}
    labels: dict[str, tuple[str, str]] = {}
    for row in records:
        key = (row["pair"], row["method"], row["metric"], row["seed"])
        if key in values:
            raise ValueError(f"duplicate observation for {key}")
        values[key] = row["value"]
        labels[row["pair"]] = (row["dataset"], row["backbone"])

    grouped: dict[tuple[str, str, str], list[float]] = defaultdict(list)
    seed_ids: dict[tuple[str, str, str], list[int | None]] = defaultdict(list)
    for (pair, method, metric, seed), value in values.items():
        grouped[(pair, method, metric)].append(value)
        seed_ids[(pair, method, metric)].append(seed)

    seed_schedules: dict[str, list[int] | None] = {}
    preaggregated_groups = []
    for key, observations in seed_ids.items():
        pair = key[0]
        has_seed = [seed is not None for seed in observations]
        if any(has_seed) and not all(has_seed):
            raise ValueError(f"{key} mixes pair-mean and seed-level observations")
        if not any(has_seed):
            if pair in seed_schedules and seed_schedules[pair] is not None:
                raise ValueError(
                    f"pair {pair} mixes pair-mean and seed-level groups"
                )
            preaggregated_groups.append(key)
            seed_schedules.setdefault(pair, None)
            continue
        schedule = sorted(int(seed) for seed in observations if seed is not None)
        if expected_seeds is not None and len(schedule) != expected_seeds:
            raise ValueError(
                f"{key} has {len(schedule)} seeds; expected {expected_seeds}. "
                "Use --expected-seeds 0 only for a deliberately partial analysis"
            )
        previous = seed_schedules.get(pair, schedule)
        if previous is None or previous != schedule:
            raise ValueError(
                f"pair {pair} uses inconsistent seed sets across methods/metrics"
            )
        seed_schedules[pair] = schedule

    pairs = sorted(labels)
    if expected_pairs is not None and len(pairs) != expected_pairs:
        raise ValueError(
            f"expected {expected_pairs} feasible pairs, found {len(pairs)}; "
            "use --expected-pairs 0 only for a deliberately partial analysis"
        )
    changes: dict[str, list[float]] = {metric: [] for metric in METRICS}
    pair_rows: list[dict[str, Any]] = []
    for pair in pairs:
        for metric in METRICS:
            ungsl_key = (pair, "ungsl", metric)
            fairu_key = (pair, "fairu", metric)
            if ungsl_key not in grouped or fairu_key not in grouped:
                raise ValueError(f"pair {pair} is missing {metric} for one method")
            ungsl = statistics.fmean(grouped[ungsl_key])
            fairu = statistics.fmean(grouped[fairu_key])
            # Fairness gaps are lower-is-better, so orient them in the opposite
            # direction from utility metrics.
            change = fairu - ungsl if metric in UTILITY_METRICS else ungsl - fairu
            changes[metric].append(change)
            pair_rows.append({
                "pair": pair,
                "dataset": labels[pair][0],
                "backbone": labels[pair][1],
                "metric": metric,
                "ungsl_mean": ungsl,
                "fairu_mean": fairu,
                "change": change,
                "n_seeds_ungsl": len(grouped[ungsl_key]),
                "n_seeds_fairu": len(grouped[fairu_key]),
                "observation_kind": (
                    "seed_level" if seed_schedules.get(pair) is not None
                    else "preaggregated_pair_mean_unverified"
                ),
            })
    seed_counts = sorted({
        (len(grouped[(pair, method, metric)])
         for pair in pairs for method in ("ungsl", "fairu") for metric in METRICS)
    })
    return changes, {
        "pairs": len(pairs),
        "pair_ids": pairs,
        "seed_counts_observed": seed_counts,
        "seed_schedules": seed_schedules,
        "preaggregated_group_count": len(preaggregated_groups),
        "pair_rows": pair_rows,
    }


def wilcoxon(change: list[float], method: str = "auto") -> dict[str, Any]:
    """Run a two-sided signed-rank test and expose its rank components."""
    nonzero = [value for value in change if value != 0.0]
    if not nonzero:
        return {
            "statistic": 0.0,
            "p_raw": 1.0,
            "n": len(change),
            "n_nonzero": 0,
            "w_plus": 0.0,
            "w_minus": 0.0,
            "rank_biserial": 0.0,
            "scipy_method": method,
        }
    try:
        from scipy.stats import rankdata, wilcoxon as scipy_wilcoxon
    except ImportError as error:  # pragma: no cover - dependency is declared
        raise SystemExit(
            "scipy is required for Section 6.4 analysis; install requirements.txt"
        ) from error
    try:
        result = scipy_wilcoxon(
            nonzero,
            zero_method="wilcox",
            correction=False,
            alternative="two-sided",
            method=method,
        )
    except ValueError as error:
        raise ValueError(f"Wilcoxon failed: {error}") from error
    ranks = rankdata([abs(value) for value in nonzero], method="average")
    w_plus = float(sum(rank for rank, value in zip(ranks, nonzero) if value > 0))
    w_minus = float(sum(rank for rank, value in zip(ranks, nonzero) if value < 0))
    denominator = w_plus + w_minus
    return {
        "statistic": float(result.statistic),
        "p_raw": float(result.pvalue),
        "n": len(change),
        "n_nonzero": len(nonzero),
        "w_plus": w_plus,
        "w_minus": w_minus,
        "rank_biserial": (w_plus - w_minus) / denominator if denominator else 0.0,
        "scipy_method": method,
    }


def holm_adjust(p_values: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values, preserving metric names."""
    ordered = sorted(p_values.items(), key=lambda item: (item[1], item[0]))
    adjusted: dict[str, float] = {}
    running = 0.0
    total = len(ordered)
    for index, (metric, p_value) in enumerate(ordered):
        running = max(running, min(1.0, (total - index) * p_value))
        adjusted[metric] = running
    return adjusted


def load_expected(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read expected summary {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError("expected summary must be a JSON object")
    # DASFAA Table 3 is the beta* controlled comparison.  Its protocol file
    # nests the Wilcoxon/Holm reference under the correct Section 6.4 heading.
    section = value.get("section_6_4_significance")
    if isinstance(section, dict) and isinstance(section.get("metrics"), dict):
        return section
    # Accept the earlier flat schema only as a backwards-compatible input.
    if isinstance(value.get("metrics"), dict):
        return value
    raise ValueError(
        "expected summary must contain section_6_4_significance.metrics "
        "or a legacy flat metrics object"
    )


def compare_expected(observed: dict[str, Any], expected: dict[str, Any], tolerance: float) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    for metric in METRICS:
        exp = expected.get("metrics", {}).get(metric, {})
        got = observed["metrics"][metric]
        if not isinstance(exp, dict):
            checks[metric] = {"available": False, "reason": "no expected metric"}
            continue
        fields = {}
        for field in ("improved_pairs", "median_change", "p_holm"):
            if field not in exp:
                continue
            difference = abs(float(got[field]) - float(exp[field]))
            fields[field] = {
                "expected": exp[field],
                "observed": got[field],
                "absolute_error": difference,
                "within_tolerance": difference <= tolerance,
            }
        if "p_holm_upper_bound" in exp:
            bound = float(exp["p_holm_upper_bound"])
            observed_p = float(got["p_holm"])
            excess = max(0.0, observed_p - bound)
            fields["p_holm_upper_bound"] = {
                "expected_upper_bound": bound,
                "observed": observed_p,
                "absolute_error": excess,
                "within_tolerance": observed_p <= bound + tolerance,
            }
        checks[metric] = fields
    return {
        "source": expected.get("source", "unspecified"),
        "tolerance": tolerance,
        "metrics": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="paired result CSV/JSON")
    parser.add_argument("--output", type=Path, help="write machine-readable JSON report")
    parser.add_argument(
        "--pair-output", type=Path, help="write oriented per-pair changes as CSV"
    )
    parser.add_argument(
        "--expected", type=Path, help="published Section 6.4 reference summary (comparison only)"
    )
    parser.add_argument(
        "--expected-pairs", type=int, default=DEFAULT_EXPECTED_PAIRS,
        help="required number of feasible pairs (default: 43; 0 disables the check)",
    )
    parser.add_argument(
        "--expected-seeds", type=int, default=DEFAULT_EXPECTED_SEEDS,
        help="required matched seeds per pair/method/metric (default: 5; 0 disables the check)",
    )
    parser.add_argument(
        "--holm-tolerance", type=float, default=1e-9,
        help="absolute tolerance used by --verify-expected (default: 1e-9)",
    )
    parser.add_argument(
        "--wilcoxon-method", choices=("auto", "approx", "exact"), default="auto",
        help="SciPy signed-rank p-value method; auto is robust to ties",
    )
    parser.add_argument(
        "--verify-expected", action="store_true",
        help="return nonzero when all supplied reference fields are not within tolerance",
    )
    args = parser.parse_args(argv)
    if args.expected_pairs < 0:
        parser.error("--expected-pairs must be non-negative")
    if args.expected_seeds < 0:
        parser.error("--expected-seeds must be non-negative")
    if args.holm_tolerance < 0:
        parser.error("--holm-tolerance must be non-negative")
    try:
        rows = expand_rows(load_rows(args.input))
        changes, audit = paired_changes(
            rows,
            None if args.expected_pairs == 0 else args.expected_pairs,
            None if args.expected_seeds == 0 else args.expected_seeds,
        )
        tests = {
            metric: wilcoxon(changes[metric], method=args.wilcoxon_method)
            for metric in METRICS
        }
        adjusted = holm_adjust({metric: tests[metric]["p_raw"] for metric in METRICS})
        metrics: dict[str, Any] = {}
        for metric in METRICS:
            change = changes[metric]
            test = tests[metric]
            metrics[metric] = {
                **test,
                "improved_pairs": sum(value > 0 for value in change),
                "median_change": float(statistics.median(change)),
                "p_holm": adjusted[metric],
                "direction": "higher_is_better" if metric in UTILITY_METRICS else "lower_is_better",
            }
    except (OSError, ValueError) as error:
        print(f"Section 6.4 analysis failed: {error}", file=sys.stderr)
        return 2

    input_bytes = args.input.read_bytes()
    report: dict[str, Any] = {
        "schema_version": 1,
        "analysis": "section6_4_wilcoxon_signed_rank_holm",
        "reference_status": "computed_from_input",
        "input": {
            "path": args.input.as_posix(),
            "sha256": hashlib.sha256(input_bytes).hexdigest(),
            "row_count": len(rows),
        },
        "protocol": {
            "paired_unit": "dataset-backbone pair",
            "seed_aggregation": "arithmetic mean within each pair and method",
            "alternative": "two-sided",
            "zero_method": "wilcox",
            "correction": "none before Holm",
            "holm_family": list(METRICS),
            "change_orientation": "FairU minus UnGSL for utility; UnGSL minus FairU for gaps",
            "expected_feasible_pairs": args.expected_pairs or None,
            "expected_matched_seeds": args.expected_seeds or None,
            "seedless_pair_mean_status": "accepted_but_seed_schedule_unverified",
        },
        "audit": {
            "pair_count": audit["pairs"],
            "pair_ids": audit["pair_ids"],
            "seed_counts_observed": audit["seed_counts_observed"],
            "seed_schedules": audit["seed_schedules"],
            "preaggregated_group_count": audit["preaggregated_group_count"],
        },
        "metrics": metrics,
    }
    if args.expected:
        try:
            expected = load_expected(args.expected)
            report["reference_comparison"] = compare_expected(
                report, expected, args.holm_tolerance
            )
        except (OSError, ValueError) as error:
            print(f"Expected-summary comparison failed: {error}", file=sys.stderr)
            return 2

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if args.pair_output:
        args.pair_output.parent.mkdir(parents=True, exist_ok=True)
        with args.pair_output.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                fieldnames=("pair", "dataset", "backbone", "metric", "ungsl_mean", "fairu_mean", "change", "n_seeds_ungsl", "n_seeds_fairu", "observation_kind"),
            )
            writer.writeheader()
            writer.writerows(audit["pair_rows"])

    print(json.dumps({"pair_count": audit["pairs"], "metrics": metrics}, indent=2, sort_keys=True))
    if args.verify_expected and "reference_comparison" not in report:
        print("--verify-expected requires --expected", file=sys.stderr)
        return 2
    if args.verify_expected:
        failures = []
        for metric, fields in report["reference_comparison"]["metrics"].items():
            for field, check in fields.items():
                if not check.get("within_tolerance", False):
                    failures.append(f"{metric}.{field}")
        if failures:
            print("Reference mismatch: " + ", ".join(failures), file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
