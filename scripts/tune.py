#!/usr/bin/env python3
"""Run a bounded, validation-only hyperparameter search for FairU-GSL."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import itertools
import json
import math
import random
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config_schema import (  # noqa: E402
    FORBIDDEN_FIXED_PARAMETER_KEYS,
    RUNNABLE_BACKBONES,
    effective_config,
    normalized_backbone,
    semantic_config_errors,
)

METRICS = ("acc", "auc", "f1", "sp", "eo")
BUNDLED_DATASETS = {
    "nba", "bailA", "creditA", "germanA", "pokec_n", "pokec_z", "syn1", "syn2",
}
RESERVED_SEARCH_KEYS = {
    "backbone", "dataset", "config", "data_root", "entropy_dir", "results_dir",
    "checkpoint_dir",
    "split_file",
    "run_name", "dump_extra_path", "evaluate_test", "model_selection",
    "n_runs", "seed", "n_epochs", "patience", "device", "deterministic",
    "entropy_runs", "entropy_epochs", "entropy_seed",
    "force_recompute_entropy", "tuning_provenance",
    "paper_strict", "freeze_backbone", "backbone_pretrain_epochs",
    "paper_variant",
}
RESULT_OMITTED_CONFIG_KEYS = {
    "config", "data_root", "entropy_dir", "results_dir", "run_name",
    "dump_extra_path", "checkpoint_dir",
}
FINAL_MUTABLE_CONFIG_KEYS = RESULT_OMITTED_CONFIG_KEYS | {
    "evaluate_test", "n_runs", "device", "tuning_provenance",
}


def load_json_object(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {repo_display(path)}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def serialized_json(value: object) -> str:
    """Return the exact deterministic text written for a JSON artifact."""
    return json.dumps(value, indent=2, sort_keys=True) + "\n"


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(serialized_json(value).encode("utf-8"))


def append_event(output_dir: Path, event: dict) -> None:
    record = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        **event,
    }
    with (output_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, sort_keys=True) + "\n")


def short_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:10]


def full_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def matches_fixed_value(observed: object, expected: object) -> bool:
    """Compare JSON values without treating booleans as integers."""
    if isinstance(expected, bool):
        return isinstance(observed, bool) and observed is expected
    if isinstance(expected, int):
        return isinstance(observed, int) and not isinstance(observed, bool) and observed == expected
    if isinstance(expected, float):
        return (
            isinstance(observed, (int, float))
            and not isinstance(observed, bool)
            and float(observed) == expected
        )
    return type(observed) is type(expected) and observed == expected


def scientific_config_hash(values: dict) -> str:
    values = effective_config(values)
    scientific = {
        key: value
        for key, value in values.items()
        if not key.startswith("_") and key not in FINAL_MUTABLE_CONFIG_KEYS
    }
    return full_hash(scientific)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_repo_path(path: Path, label: str) -> tuple[Path, Path]:
    resolved = path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()
    try:
        relative = resolved.relative_to(REPO_ROOT)
    except ValueError as error:
        raise ValueError(
            f"{label} must resolve inside the repository so records contain no "
            f"machine-specific absolute paths: {path}"
        ) from error
    return resolved, relative


def require_persisted_relative_path(path: Path, label: str) -> tuple[Path, Path]:
    """Validate a path whose original spelling will be stored in artifacts."""
    if path.is_absolute():
        raise ValueError(
            f"{label} must be repository-relative so records contain no "
            f"machine-specific absolute paths: {path}"
        )
    return require_repo_path(path, label)


def repo_display(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.name


def redact_machine_paths(path: Path) -> None:
    text = path.read_text(encoding="utf-8", errors="replace")
    replacements = {
        str(REPO_ROOT): "<REPO_ROOT>",
        REPO_ROOT.as_posix(): "<REPO_ROOT>",
        str(Path.home()): "<USER_HOME>",
        Path.home().as_posix(): "<USER_HOME>",
    }
    for raw, replacement in sorted(
        replacements.items(), key=lambda item: len(item[0]), reverse=True
    ):
        if raw:
            text = text.replace(raw, replacement)
    path.write_text(text, encoding="utf-8")


def training_source_manifest() -> dict:
    # Keep this source boundary byte-for-byte aligned with train.py and the
    # graph exporter.  A tuning result is consumed by a later final run; if
    # the lock/environment specifications are omitted here, that final run
    # will (correctly) reject the provenance as a different source tree.
    files = [REPO_ROOT / "train.py"]
    for name in ("requirements.txt", "requirements-lock.txt", "environment.yml"):
        candidate = REPO_ROOT / name
        if candidate.is_file():
            files.append(candidate)
    for directory in ("src", "models", "scripts"):
        files.extend(sorted((REPO_ROOT / directory).rglob("*.py")))
    hashes = {
        path.relative_to(REPO_ROOT).as_posix(): file_sha256(path)
        for path in sorted(set(files))
    }
    return {
        "sha256": full_hash(hashes),
        "file_count": len(hashes),
        "files": hashes,
    }


def dataset_file_manifest(data_root: Path, dataset: str) -> dict:
    root, _ = require_repo_path(data_root, "data root")
    dataset_root = (root / dataset).resolve()
    try:
        dataset_root.relative_to(root)
    except ValueError as error:
        raise ValueError(
            f"dataset must resolve inside the configured data root: {dataset}"
        ) from error
    if not dataset_root.is_dir():
        raise ValueError(
            f"dataset directory does not exist: {repo_display(dataset_root)}"
        )
    files = sorted(path for path in dataset_root.rglob("*") if path.is_file())
    if not files:
        raise ValueError(
            f"dataset directory contains no files: {repo_display(dataset_root)}"
        )
    hashes = {
        path.relative_to(dataset_root).as_posix(): file_sha256(path)
        for path in files
    }
    return {
        "sha256": full_hash(hashes),
        "file_count": len(hashes),
        "files": hashes,
    }


def validated_manifest_hash(value: object, label: str, display_path: str) -> str:
    if not isinstance(value, dict) or not isinstance(value.get("files"), dict):
        raise ValueError(f"{display_path} has no valid {label} manifest")
    digest = full_hash(value["files"])
    if value.get("sha256") != digest or value.get("file_count") != len(value["files"]):
        raise ValueError(f"{display_path} has an invalid {label} manifest hash")
    return digest


def known_training_config_keys() -> set[str]:
    files = [REPO_ROOT / "train.py"]
    files.extend(sorted((REPO_ROOT / "models").rglob("*.py")))
    files.extend(sorted((REPO_ROOT / "src").rglob("*.py")))
    keys = {"tuning_provenance"}
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            function = node.func
            if (
                isinstance(function, ast.Attribute)
                and function.attr == "get"
                and isinstance(function.value, ast.Name)
                and function.value.id == "conf"
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                keys.add(node.args[0].value)
            if (
                isinstance(function, ast.Attribute)
                and function.attr == "add_argument"
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value.startswith("--")
            ):
                keys.add(node.args[0].value[2:].replace("-", "_"))
    return keys


def expand_space(search_space: dict) -> list[dict]:
    parameters = search_space.get("parameters")
    if not isinstance(parameters, dict) or not parameters:
        raise ValueError("search space must define a non-empty 'parameters' object")

    keys = sorted(parameters)
    values = []
    for key in keys:
        choices = parameters[key]
        if not isinstance(choices, list) or not choices:
            raise ValueError(f"search parameter {key!r} must have a non-empty list")
        values.append(choices)
    return [dict(zip(keys, combination)) for combination in itertools.product(*values)]


def read_trial_result(
    result_path: Path,
    expected_config: dict,
    expected_config_file_sha256: str,
    expected_source_sha256: str,
    expected_dataset_sha256: str,
) -> tuple[dict, dict, dict]:
    result = load_json_object(result_path)
    display_path = repo_display(result_path)
    if result.get("schema_version") != 2:
        raise ValueError(f"{display_path} is not a schema-v2 result")

    metadata = result.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError(f"{display_path} has no metadata object")
    if metadata.get("evaluation_split") != "validation":
        raise ValueError(f"{display_path} is not a validation-only result")

    parsed_config = result.get("config")
    if not isinstance(parsed_config, dict):
        raise ValueError(f"{display_path} has no parsed configuration object")
    parsed_config_sha256 = full_hash(parsed_config)
    if metadata.get("config_sha256") != parsed_config_sha256:
        raise ValueError(f"{display_path} has an invalid parsed-config hash")

    for key, expected in expected_config.items():
        if key.startswith("_") or key in RESULT_OMITTED_CONFIG_KEYS or key == "device":
            continue
        if key == "backbone":
            expected = str(expected).upper()
        if key not in parsed_config or parsed_config[key] != expected:
            raise ValueError(
                f"{display_path} does not match the scheduled value for {key!r}"
            )

    provenance = result.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError(f"{display_path} has no provenance object")
    config_input = provenance.get("config_input")
    config_input_sha256 = (
        config_input.get("sha256") if isinstance(config_input, dict) else None
    )
    if not isinstance(config_input_sha256, str) or not re.fullmatch(
        r"[0-9a-f]{64}", config_input_sha256
    ):
        raise ValueError(f"{display_path} has no valid input config file hash")
    if config_input_sha256 != expected_config_file_sha256:
        raise ValueError(
            f"{display_path} input config file hash differs from search preregistration"
        )
    source = provenance.get("source")
    dataset = provenance.get("dataset")
    source_sha256 = validated_manifest_hash(source, "source", display_path)
    dataset_sha256 = validated_manifest_hash(dataset, "dataset", display_path)
    if source_sha256 != expected_source_sha256:
        raise ValueError(f"{display_path} source hash differs from search preregistration")
    if dataset_sha256 != expected_dataset_sha256:
        raise ValueError(f"{display_path} data hash differs from search preregistration")

    # A supplied fixed split is part of the validation contract.  Require the
    # run-level provenance emitted by train.py to show that the NPZ and its
    # index digest were actually validated, rather than merely carrying a
    # path in the input config.
    if expected_config.get("split_file"):
        split = provenance.get("split")
        if not isinstance(split, dict) or split.get("source") != "fixed_split_file" \
                or split.get("validated") is not True:
            raise ValueError(
                f"{display_path} lacks validated fixed-split provenance"
            )
        for key in ("sha256", "index_digest", "dataset_manifest_sha256",
                    "labels_sha256", "sensitive_sha256"):
            value = split.get(key)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise ValueError(
                    f"{display_path} has an invalid fixed-split {key}"
                )

    runs = result.get("runs")
    expected_runs = parsed_config.get("n_runs")
    if (
        isinstance(expected_runs, bool)
        or not isinstance(expected_runs, int)
        or expected_runs < 1
        or not isinstance(runs, list)
        or len(runs) != expected_runs
    ):
        raise ValueError(f"{display_path} has an unexpected number of run records")
    base_seed = parsed_config.get("seed")
    if isinstance(base_seed, bool) or not isinstance(base_seed, int):
        raise ValueError(f"{display_path} has no valid base seed")
    expected_run_seeds = [base_seed + 1000 * run for run in range(expected_runs)]
    if metadata.get("run_seeds") != expected_run_seeds:
        raise ValueError(f"{display_path} metadata run seeds differ from the schedule")
    observed_run_seeds = [
        run.get("seed") if isinstance(run, dict) else None for run in runs
    ]
    if observed_run_seeds != expected_run_seeds:
        raise ValueError(f"{display_path} per-run seeds differ from the schedule")
    expected_deterministic = parsed_config.get("deterministic", False)
    if not isinstance(expected_deterministic, bool):
        raise ValueError(f"{display_path} has an invalid deterministic setting")
    if metadata.get("deterministic_requested") is not expected_deterministic:
        raise ValueError(
            f"{display_path} deterministic metadata differs from its configuration"
        )
    if any(
        not isinstance(run, dict) or run.get("evaluation_split") != "validation"
        for run in runs
    ):
        raise ValueError(f"{display_path} contains a non-validation run record")
    if expected_config.get("split_file"):
        split_digests = {
            run.get("split_provenance", {}).get("index_digest")
            for run in runs
            if isinstance(run.get("split_provenance"), dict)
        }
        if split_digests != {provenance["split"].get("index_digest")}:
            raise ValueError(
                f"{display_path} outer runs do not share one fixed split digest"
            )
    entropy_hashes = set()
    for run in runs:
        entropy = run.get("entropy")
        entropy_sha256 = entropy.get("sha256") if isinstance(entropy, dict) else None
        if not isinstance(entropy_sha256, str) or not re.fullmatch(
            r"[0-9a-f]{64}", entropy_sha256
        ):
            raise ValueError(f"{display_path} has an invalid entropy tensor hash")
        entropy_hashes.add(entropy_sha256)
    if len(entropy_hashes) != 1:
        raise ValueError(
            f"{display_path} uses multiple entropy tensors; the final artifact "
            "cannot be frozen from this trial"
        )

    summary = result.get("summary", {})
    metrics = {}
    for key in METRICS:
        values = []
        for run in runs:
            raw_value = run.get(key)
            if isinstance(raw_value, bool):
                raise ValueError(f"{display_path} has an invalid run value for {key}")
            try:
                value = float(raw_value)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"{display_path} has an invalid run value for {key}"
                ) from error
            if not math.isfinite(value):
                raise ValueError(f"{display_path} has a non-finite run value for {key}")
            values.append(value)

        mean = math.fsum(values) / len(values)
        population_std = math.sqrt(
            math.fsum((value - mean) ** 2 for value in values) / len(values)
        )
        try:
            saved_mean = float(summary[key]["mean"])
            saved_std = float(summary[key]["std"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"{display_path} has no valid summary for {key}") from error
        if not math.isfinite(saved_mean) or not math.isfinite(saved_std):
            raise ValueError(f"{display_path} has a non-finite summary for {key}")
        if not math.isclose(saved_mean, mean, rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError(f"{display_path} summary mean disagrees with runs for {key}")
        if not math.isclose(saved_std, population_std, rel_tol=1e-12, abs_tol=1e-9):
            raise ValueError(f"{display_path} summary std disagrees with runs for {key}")
        metrics[key] = mean
    metrics["paper_score"] = 100.0 - metrics["acc"] + metrics["sp"] + metrics["eo"]
    audit = {
        "config_sha256": parsed_config_sha256,
        "input_config_file_sha256": config_input_sha256,
        "source_sha256": source_sha256,
        "dataset_sha256": dataset_sha256,
        "entropy_sha256": next(iter(entropy_hashes)),
        "result_sha256": file_sha256(result_path),
    }
    return metrics, parsed_config.copy(), audit


def write_leaderboard(output_dir: Path, rows: list[dict]) -> None:
    write_json(output_dir / "leaderboard.json", {"trials": rows})
    fieldnames = [
        "trial", "trial_id", "status", "paper_score", "acc", "auc", "f1", "sp", "eo",
        "parameters", "input_config_canonical_sha256", "input_config_file_sha256",
        "config_sha256", "source_sha256", "dataset_sha256", "entropy_sha256",
        "result_sha256", "runtime_seconds", "config", "result", "log", "error",
    ]
    with (output_dir / "leaderboard.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = row.copy()
            csv_row["parameters"] = json.dumps(row.get("parameters", {}), sort_keys=True)
            writer.writerow({key: csv_row.get(key, "") for key in fieldnames})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Bounded validation-only search; the test split is never evaluated."
    )
    parser.add_argument("--base-config", required=True, type=Path)
    parser.add_argument("--search-space", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("tuning_runs"))
    parser.add_argument("--max-trials", type=int, default=24)
    parser.add_argument("--search-seed", type=int, default=2027)
    parser.add_argument("--tuning-runs", type=int, default=3)
    parser.add_argument("--final-runs", type=int, default=5)
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if min(args.max_trials, args.tuning_runs, args.final_runs) < 1:
        raise SystemExit("max-trials, tuning-runs, and final-runs must be positive")

    try:
        base_path, base_relative = require_repo_path(args.base_config, "base config")
        space_path, space_relative = require_repo_path(args.search_space, "search space")
    except ValueError as error:
        raise SystemExit(str(error)) from error
    base = load_json_object(base_path)
    search_space = load_json_object(space_path)
    allowed_space_fields = {"backbone", "description", "fixed_parameters", "parameters"}
    unknown_space_fields = sorted(set(search_space) - allowed_space_fields)
    if unknown_space_fields:
        raise SystemExit(
            "unknown search-space field(s): " + ", ".join(unknown_space_fields)
        )
    for key in ("backbone", "dataset"):
        if not base.get(key):
            raise SystemExit(f"base configuration must define {key!r}")
    for key in ("data_root", "entropy_dir", "results_dir", "dump_extra_path", "split_file"):
        value = base.get(key)
        if value is None:
            continue
        try:
            require_persisted_relative_path(
                Path(str(value)), f"base configuration key {key!r}"
            )
        except ValueError as error:
            raise SystemExit(str(error)) from error
    search_parameters = search_space.get("parameters", {})
    if not isinstance(search_parameters, dict) or not search_parameters:
        raise SystemExit("search space must define a non-empty 'parameters' object")
    fixed_parameters = search_space.get("fixed_parameters", {})
    if not isinstance(fixed_parameters, dict):
        raise SystemExit("search-space 'fixed_parameters' must be a JSON object")
    allowed_keys = known_training_config_keys()
    unknown_base = sorted(set(base) - allowed_keys)
    if unknown_base:
        raise SystemExit("unknown base configuration key(s): " + ", ".join(unknown_base))
    private_base = sorted(key for key in base if key.startswith("_"))
    if private_base:
        raise SystemExit(
            "base configuration may not set internal key(s): " + ", ".join(private_base)
        )
    if "tuning_provenance" in base:
        raise SystemExit(
            "base configuration may not contain tuning_provenance; start each "
            "validation-only search from an unfrozen base configuration"
        )
    unknown_search = sorted(set(search_parameters) - allowed_keys)
    if unknown_search:
        raise SystemExit("unknown search parameter(s): " + ", ".join(unknown_search))
    private_search = sorted(key for key in search_parameters if key.startswith("_"))
    if private_search:
        raise SystemExit(
            "search space may not set internal key(s): " + ", ".join(private_search)
        )
    unknown_fixed = sorted(set(fixed_parameters) - allowed_keys)
    if unknown_fixed:
        raise SystemExit("unknown fixed parameter(s): " + ", ".join(unknown_fixed))
    private_fixed = sorted(key for key in fixed_parameters if key.startswith("_"))
    if private_fixed:
        raise SystemExit(
            "fixed parameters may not set internal key(s): " + ", ".join(private_fixed)
        )
    forbidden_fixed = sorted(
        set(fixed_parameters) & FORBIDDEN_FIXED_PARAMETER_KEYS
    )
    if forbidden_fixed:
        raise SystemExit(
            "fixed_parameters may not claim tuner-overridden control key(s): "
            + ", ".join(forbidden_fixed)
        )
    overlap = sorted(set(search_parameters) & set(fixed_parameters))
    if overlap:
        raise SystemExit(
            "parameter(s) cannot be both fixed and searched: " + ", ".join(overlap)
        )

    backbone = normalized_backbone(base["backbone"])
    if backbone not in RUNNABLE_BACKBONES:
        raise SystemExit(f"base configuration has unsupported backbone: {base['backbone']}")
    if base["backbone"] != backbone:
        raise SystemExit(f"base configuration must use canonical backbone name {backbone!r}")
    declared_backbone = search_space.get("backbone")
    if declared_backbone is None:
        raise SystemExit("search space must declare its target 'backbone'")
    if normalized_backbone(declared_backbone) != backbone:
        raise SystemExit(
            f"search space targets {declared_backbone!r}, not base backbone {backbone!r}"
        )
    if base["dataset"] not in BUNDLED_DATASETS:
        raise SystemExit(f"base configuration has unbundled dataset: {base['dataset']}")
    reserved = sorted(set(search_parameters) & RESERVED_SEARCH_KEYS)
    if reserved:
        raise SystemExit(
            "search space may not override protocol/control key(s): "
            + ", ".join(reserved)
        )

    for key, expected in fixed_parameters.items():
        if key not in base:
            raise SystemExit(
                f"base configuration must explicitly define fixed parameter {key!r}"
            )
        if not matches_fixed_value(base[key], expected):
            raise SystemExit(
                f"base configuration value for {key!r} must be fixed at {expected!r}"
            )

    base_semantic_errors = semantic_config_errors(
        backbone, base, explicit_keys=set(base)
    )
    if base_semantic_errors:
        raise SystemExit("; ".join(base_semantic_errors))

    candidate_space = expand_space(search_space)
    for candidate in candidate_space:
        candidate_config = base.copy()
        candidate_config.update(candidate)
        candidate_errors = semantic_config_errors(
            backbone,
            candidate_config,
            explicit_keys=set(base) | set(candidate),
        )
        if candidate_errors:
            raise SystemExit(
                "invalid search candidate "
                + json.dumps(candidate, sort_keys=True)
                + ": "
                + "; ".join(candidate_errors)
            )
    candidates = candidate_space.copy()
    random.Random(args.search_seed).shuffle(candidates)
    candidates = candidates[: min(args.max_trials, len(candidates))]
    schedule = [
        {
            "trial": index,
            "trial_id": f"trial-{index:04d}-{short_hash(parameters)}",
            "parameters": parameters,
        }
        for index, parameters in enumerate(candidates, start=1)
    ]

    print(f"Candidate space: {len(candidate_space):,}")
    print(f"Scheduled trials: {len(candidates)}")
    print("Selection: minimize 100 - ACC_val + deltaSP_val + deltaEO_val")
    print("Tie-break: higher validation AUC, then lower trial index")

    if args.dry_run:
        for trial in schedule:
            print(f"{trial['trial_id']}: {json.dumps(trial['parameters'], sort_keys=True)}")
        return 0

    preflight = subprocess.run(
        [
            sys.executable,
            "-B",
            "scripts/validate_artifact.py",
            "--scan-path",
            base_relative.as_posix(),
            "--scan-path",
            space_relative.as_posix(),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if preflight.returncode != 0:
        detail = (preflight.stdout + preflight.stderr).strip()
        raise SystemExit(f"artifact preflight failed before tuning:\n{detail}")
    print(preflight.stdout.strip())

    try:
        output_dir, output_relative = require_repo_path(args.output_dir, "output directory")
    except ValueError as error:
        raise SystemExit(str(error)) from error
    if output_dir.exists():
        raise SystemExit(
            f"output path already exists: {output_relative.as_posix()}; "
            "choose a new directory to avoid mixing or overwriting trials"
        )

    config_dir = output_dir / "configs"
    log_dir = output_dir / "logs"
    run_root = output_dir / "runs"
    run_root_relative = (output_relative / "runs").as_posix()

    prepared_configs = {}
    for trial in schedule:
        trial_config = base.copy()
        trial_config.update(trial["parameters"])
        trial_config.update({
            "evaluate_test": False,
            "model_selection": "paper",
            "n_runs": args.tuning_runs,
            "results_dir": run_root_relative,
            "run_name": trial["trial_id"],
        })
        config_text = serialized_json(trial_config)
        trial["input_config_canonical_sha256"] = full_hash(trial_config)
        trial["input_config_file_sha256"] = hashlib.sha256(
            config_text.encode("utf-8")
        ).hexdigest()
        prepared_configs[trial["trial_id"]] = trial_config

    source_manifest = training_source_manifest()
    dataset_manifest_path = REPO_ROOT / "dataset" / "checksums.sha256"
    dataset_manifest_hash = file_sha256(dataset_manifest_path)
    try:
        selected_dataset_manifest = dataset_file_manifest(
            Path(str(base.get("data_root", "dataset/"))), str(base["dataset"])
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error
    search_manifest = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "preregistered",
        "base_config": {
            "path": base_relative.as_posix(),
            "file_sha256": file_sha256(base_path),
            "canonical_sha256": full_hash(base),
            "content": base,
        },
        "search_space": {
            "path": space_relative.as_posix(),
            "file_sha256": file_sha256(space_path),
            "canonical_sha256": full_hash(search_space),
            "content": search_space,
            "target_backbone": backbone,
            "fixed_parameters_verified": fixed_parameters,
        },
        "source_manifest": source_manifest,
        "dataset_checksum_manifest": {
            "path": "dataset/checksums.sha256",
            "sha256": dataset_manifest_hash,
            "verified_before_search": True,
        },
        "selected_dataset_manifest": selected_dataset_manifest,
        "budget": {
            "candidate_space_size": len(candidate_space),
            "max_trials_requested": args.max_trials,
            "scheduled_trials": len(schedule),
            "search_seed": args.search_seed,
            "n_epochs_per_run": base.get("n_epochs", 200),
            "patience": base.get("patience", 100),
            "tuning_runs_per_trial": args.tuning_runs,
            "final_runs": args.final_runs,
            "base_seed": base.get("seed", 42),
            "tuning_run_seeds": [
                base.get("seed", 42) + 1000 * run
                for run in range(args.tuning_runs)
            ],
            "device_override": args.device,
        },
        "selection": {
            "objective": "minimize 100 - ACC_val + deltaSP_val + deltaEO_val",
            "tie_break": ["higher validation AUC", "lower trial index"],
            "model_selection": "paper",
            "evaluate_test": False,
            "aggregation": "arithmetic mean across tuning runs",
            "reported_std": "population standard deviation (ddof=0)",
        },
        "failure_policy": (
            "Record failed trials without automatic retries; inspect the saved "
            "log and preregister any replacement search."
        ),
        "config_scope": (
            "Effective parser defaults plus supplied JSON/CLI keys; inactive "
            "backbone defaults are removed, while backbone-internal conf.get "
            "defaults are not expanded."
        ),
        "scheduled_trials": schedule,
    }
    try:
        output_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as error:
        raise SystemExit(
            f"output path was claimed by another process: "
            f"{output_relative.as_posix()}"
        ) from error
    for directory in (config_dir, log_dir, run_root):
        directory.mkdir()
    write_json(output_dir / "search_manifest.json", search_manifest)
    append_event(
        output_dir,
        {
            "event": "search_preregistered",
            "manifest": "search_manifest.json",
            "scheduled_trials": len(schedule),
            "source_manifest_sha256": source_manifest["sha256"],
            "dataset_checksum_manifest_sha256": dataset_manifest_hash,
        },
    )

    rows = [
        {
            "trial": trial["trial"],
            "trial_id": trial["trial_id"],
            "status": "scheduled",
            "parameters": trial["parameters"],
            "input_config_canonical_sha256": trial[
                "input_config_canonical_sha256"
            ],
            "input_config_file_sha256": trial["input_config_file_sha256"],
            "config": f"configs/{trial['trial_id']}.json",
            "result": (
                f"runs/{str(base['backbone']).lower()}/{base['dataset']}/"
                f"{trial['trial_id']}.json"
            ),
            "log": f"logs/{trial['trial_id']}.log",
        }
        for trial in schedule
    ]
    write_leaderboard(output_dir, rows)
    parsed_configs = {}

    for trial in schedule:
        index = trial["trial"]
        parameters = trial["parameters"]
        trial_name = trial["trial_id"]
        trial_config = prepared_configs[trial_name]
        trial_config_canonical_sha256 = trial[
            "input_config_canonical_sha256"
        ]
        trial_config_file_sha256 = trial["input_config_file_sha256"]

        config_path = config_dir / f"{trial_name}.json"
        log_path = log_dir / f"{trial_name}.log"
        write_json(config_path, trial_config)
        if file_sha256(config_path) != trial_config_file_sha256:
            raise RuntimeError(
                f"generated config bytes differ from preregistration for {trial_name}"
            )

        config_relative = config_path.relative_to(REPO_ROOT).as_posix()
        command = [sys.executable, "train.py", "--config", config_relative]
        if args.device:
            command.extend(["--device", args.device])

        print(f"[{index}/{len(schedule)}] {trial_name}")
        rows[index - 1]["status"] = "running"
        write_leaderboard(output_dir, rows)
        append_event(
            output_dir,
            {
                "event": "trial_started",
                "trial": index,
                "trial_id": trial_name,
                "config": str(config_path.relative_to(output_dir)).replace("\\", "/"),
                "input_config_canonical_sha256": trial_config_canonical_sha256,
                "input_config_file_sha256": trial_config_file_sha256,
            },
        )
        trial_started = time.time()
        with log_path.open("w", encoding="utf-8") as log_stream:
            completed = subprocess.run(
                command,
                cwd=REPO_ROOT,
                stdout=log_stream,
                stderr=subprocess.STDOUT,
                check=False,
                text=True,
            )
        redact_machine_paths(log_path)
        trial_runtime = time.time() - trial_started

        result_path = run_root / str(base["backbone"]).lower() / str(base["dataset"]) / f"{trial_name}.json"
        row = {
            "trial": index,
            "trial_id": trial_name,
            "status": "failed",
            "parameters": parameters,
            "input_config_canonical_sha256": trial_config_canonical_sha256,
            "input_config_file_sha256": trial_config_file_sha256,
            "runtime_seconds": trial_runtime,
            "config": config_path.relative_to(output_dir).as_posix(),
            "result": result_path.relative_to(output_dir).as_posix(),
            "log": log_path.relative_to(output_dir).as_posix(),
        }
        if completed.returncode != 0:
            row["error"] = f"train.py exited with status {completed.returncode}"
        else:
            try:
                if file_sha256(config_path) != trial_config_file_sha256:
                    raise ValueError(
                        f"{repo_display(config_path)} changed after search preregistration"
                    )
                try:
                    current_source_manifest = training_source_manifest()
                    current_dataset_manifest = dataset_file_manifest(
                        Path(str(base.get("data_root", "dataset/"))),
                        str(base["dataset"]),
                    )
                except (OSError, ValueError) as error:
                    raise ValueError(
                        "cannot revalidate source/data manifests after the trial"
                    ) from error
                if current_source_manifest["sha256"] != source_manifest["sha256"]:
                    raise ValueError(
                        "training source changed after search preregistration"
                    )
                if (
                    current_dataset_manifest["sha256"]
                    != selected_dataset_manifest["sha256"]
                ):
                    raise ValueError(
                        "selected dataset changed after search preregistration"
                    )
                metrics, parsed_config, audit = read_trial_result(
                    result_path,
                    expected_config=trial_config,
                    expected_config_file_sha256=trial_config_file_sha256,
                    expected_source_sha256=source_manifest["sha256"],
                    expected_dataset_sha256=selected_dataset_manifest["sha256"],
                )
                row.update(metrics)
                row.update(audit)
                parsed_configs[index] = parsed_config
                row["status"] = "ok"
            except ValueError as error:
                row["error"] = str(error)
        rows[index - 1] = row
        write_leaderboard(output_dir, rows)
        append_event(
            output_dir,
            {
                "event": "trial_finished",
                **row,
            },
        )

    successful = [row for row in rows if row["status"] == "ok"]
    if not successful:
        print(
            f"No successful trials. Inspect {(output_relative / 'logs').as_posix()}",
            file=sys.stderr,
        )
        return 2

    successful.sort(key=lambda row: (row["paper_score"], -row["auc"], row["trial"]))
    best = successful[0]
    best_config = parsed_configs[best["trial"]].copy()
    best_config.update({
        "evaluate_test": True,
        "model_selection": "paper",
        "n_runs": args.final_runs,
        "data_root": base.get("data_root", "dataset/"),
        "entropy_dir": base.get("entropy_dir", "entropy/"),
        "results_dir": base.get("results_dir", "results/"),
        "tuning_provenance": {
            "search_manifest": (
                output_relative / "search_manifest.json"
            ).as_posix(),
            "source_manifest_sha256": source_manifest["sha256"],
            "dataset_checksum_manifest_sha256": dataset_manifest_hash,
            "selected_dataset_sha256": selected_dataset_manifest["sha256"],
            "selected_entropy_sha256": best["entropy_sha256"],
            "base_config_sha256": full_hash(base),
            "search_space_sha256": full_hash(search_space),
            "search_seed": args.search_seed,
            "max_trials": len(schedule),
            "final_runs": args.final_runs,
            "selected_trial": best["trial"],
            "selected_trial_id": best["trial_id"],
            "validation_score": best["paper_score"],
            "selected_result_sha256": best["result_sha256"],
            "selected_config_sha256": best["config_sha256"],
            "selected_input_config_file_sha256": best[
                "input_config_file_sha256"
            ],
        },
    })
    best_config.pop("config", None)
    best_config.pop("run_name", None)
    best_config["tuning_provenance"]["frozen_scientific_config_sha256"] = (
        scientific_config_hash(best_config)
    )
    append_event(
        output_dir,
        {
            "event": "search_selected",
            "trial": best["trial"],
            "trial_id": best["trial_id"],
            "paper_score": best["paper_score"],
            "best_config": "best_config.json",
            "frozen_scientific_config_sha256": best_config[
                "tuning_provenance"
            ]["frozen_scientific_config_sha256"],
        },
    )

    selected_config_path = output_dir / best["config"]
    selected_result_path = output_dir / best["result"]
    events_path = output_dir / "events.jsonl"
    leaderboard_json_path = output_dir / "leaderboard.json"
    leaderboard_csv_path = output_dir / "leaderboard.csv"
    best_config["tuning_provenance"].update({
        "search_manifest_sha256": file_sha256(
            output_dir / "search_manifest.json"
        ),
        "selected_trial_config": selected_config_path.relative_to(
            REPO_ROOT
        ).as_posix(),
        "selected_result": selected_result_path.relative_to(REPO_ROOT).as_posix(),
        "trial_events": events_path.relative_to(REPO_ROOT).as_posix(),
        "trial_events_sha256": file_sha256(events_path),
        "leaderboard_json": leaderboard_json_path.relative_to(REPO_ROOT).as_posix(),
        "leaderboard_json_sha256": file_sha256(leaderboard_json_path),
        "leaderboard_csv": leaderboard_csv_path.relative_to(REPO_ROOT).as_posix(),
        "leaderboard_csv_sha256": file_sha256(leaderboard_csv_path),
    })
    write_json(output_dir / "best_config.json", best_config)

    postflight = subprocess.run(
        [
            sys.executable,
            "-B",
            "scripts/validate_artifact.py",
            "--scan-path",
            output_relative.as_posix(),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if postflight.returncode != 0:
        detail = (postflight.stdout + postflight.stderr).strip()
        raise SystemExit(f"generated bundle validation failed:\n{detail}")
    print(postflight.stdout.strip())

    print(f"Selected trial {best['trial']} with score {best['paper_score']:.4f}")
    print(f"Frozen final config: {(output_relative / 'best_config.json').as_posix()}")
    print("Run that config once with evaluate_test=true for final test reporting.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
