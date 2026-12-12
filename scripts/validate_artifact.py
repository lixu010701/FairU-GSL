#!/usr/bin/env python3
"""Run dependency-free static and data integrity checks for the artifact."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import itertools
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config_schema import (  # noqa: E402
    FORBIDDEN_FIXED_PARAMETER_KEYS,
    RUNNABLE_BACKBONES,
    normalized_backbone,
    semantic_config_errors,
)
from tune import (  # noqa: E402
    full_hash as tuner_full_hash,
    read_trial_result,
    require_persisted_relative_path,
)

BUNDLED_DATASETS = {"nba", "bailA", "creditA", "germanA", "pokec_n", "pokec_z", "syn1", "syn2"}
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
EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
ABSOLUTE_PATH_RE = re.compile(
    r"(?:\b[A-Za-z]:[\\/]|\\\\[^\\/\s]+[\\/][^\s]+|"
    r"(?<![A-Za-z0-9_.-])/(?:home|Users|workspace|mnt|tmp|root|scratch|data|work|opt|gpfs|"
    r"lustre|cluster|projects?|fsx|nfs|private/var)(?:/|\b))"
)
MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


def known_training_config_keys(errors: list[str]) -> set[str]:
    files = [REPO_ROOT / "train.py"]
    files.extend(sorted((REPO_ROOT / "models").rglob("*.py")))
    files.extend(sorted((REPO_ROOT / "src").rglob("*.py")))
    keys = {"tuning_provenance"}
    for path in files:
        try:
            tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except (OSError, SyntaxError, UnicodeError) as error:
            errors.append(f"Cannot inspect config keys in {path.relative_to(REPO_ROOT)}: {error}")
            continue
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            if (
                node.args
                and isinstance(function, ast.Attribute)
                and function.attr == "get"
                and isinstance(function.value, ast.Name)
                and function.value.id == "conf"
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                keys.add(node.args[0].value)
            if (
                node.args
                and isinstance(function, ast.Attribute)
                and function.attr == "add_argument"
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
                and node.args[0].value.startswith("--")
            ):
                keys.add(node.args[0].value[2:].replace("-", "_"))
    return keys


def check_python_ast(errors: list[str]) -> int:
    files = sorted(REPO_ROOT.rglob("*.py"))
    for path in files:
        if any(part in {".git", "results", "entropy", "tuning_runs"} for part in path.parts):
            continue
        try:
            ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
        except (OSError, SyntaxError, UnicodeError) as error:
            errors.append(f"Python parse failed: {path.relative_to(REPO_ROOT)}: {error}")
    return len(files)


def check_protocol_contracts(errors: list[str]) -> int:
    """Exercise dependency-free selection and semantic-schema regressions."""
    schema_cases = [
        ("GRCN use_phi", "GRCN", {"use_phi": False}, False),
        ("GRCN accepts shared FairU tau", "GRCN", {"tau": 2.0}, False),
        ("GRCN rejects non-paper tau", "GRCN", {"tau": 1.0}, True),
        (
            "PROSE separates bootstrap tau",
            "PROSE",
            {
                "fair_mode": "default",
                "tau": 2.0,
                "bootstrap_tau": 0.5,
                "epsilon": 0.1,
            },
            False,
        ),
        ("SLAPS rejects D", "SLAPS", {"fair_mode": "D"}, True),
        (
            "IDGL G positive weight",
            "IDGL",
            {"fair_mode": "G", "graph_fair_weight": 0.5},
            False,
        ),
        ("IDGL G zero weight", "IDGL", {"fair_mode": "G"}, True),
        ("IDGL F blocked", "IDGL", {"fair_mode": "F"}, True),
        ("PROGNN accepts shared use_phi", "PROGNN", {"use_phi": False}, False),
        (
            "PROGNN E offset",
            "PROGNN",
            {"fair_mode": "E", "delta_eps_init": 0.0},
            False,
        ),
        (
            "PROGNN E rejects fixed offset",
            "PROGNN",
            {"fair_mode": "E", "delta_eps_init": 0.0, "delta_eps": 0.2},
            True,
        ),
        ("PROSE rejects adversarial hidden loss", "PROSE", {"adv_weight": 0.1}, True),
        (
            "scalable IDGL rejects contrastive hidden loss",
            "IDGL",
            {"scalable_run": True, "fair_cl_weight": 0.1},
            True,
        ),
        (
            "dense IDGL accepts adversarial hidden loss",
            "IDGL",
            {"scalable_run": False, "adv_weight": 0.1},
            False,
        ),
        (
            "paper strict stage contract",
            "GRCN",
            {
                "paper_strict": True,
                "freeze_backbone": True,
                "backbone_pretrain_epochs": 1,
            },
            False,
        ),
        (
            "paper strict rejects unfrozen backbone",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": False,
             "backbone_pretrain_epochs": 1},
            True,
        ),
        (
            "paper strict rejects missing stage budget",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True},
            True,
        ),
        (
            "paper strict fixes validation selection rule",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "model_selection": "best_val_acc"},
            True,
        ),
        (
            "paper Section 6.10 accepts GRCN CreditA label ratio",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "minority_label_ratio": 0.4,
             "dataset": "creditA"},
            False,
        ),
        (
            "paper Section 6.10 rejects unprinted ratio",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "minority_label_ratio": 0.5,
             "dataset": "creditA"},
            True,
        ),
        (
            "paper Section 6.10 rejects another backbone",
            "PROGNN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "minority_label_ratio": 0.4,
             "dataset": "creditA"},
            True,
        ),
        (
            "paper strict SFS all ablation",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1,
             "paper_variant": "ablation_sfs_all", "sfs_scope": "all"},
            False,
        ),
        (
            "paper strict main rejects SFS all",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "paper_variant": "main",
             "sfs_scope": "all"},
            True,
        ),
        (
            "paper strict w/o Lstruct",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1,
             "paper_variant": "ablation_wo_lstruct", "fair_alpha_struct": 0.0},
            False,
        ),
        (
            "paper strict GRCN rejects observed fallback",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "skip_graph_learning": True},
            True,
        ),
        (
            "paper strict fixes entropy ensemble K=3",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "entropy_runs": 1},
            True,
        ),
        (
            "paper strict fixes validation selection rule",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "model_selection": "tradeoff"},
            True,
        ),
        (
            "paper Section 6.3 accepts printed UnGSL beta grid control",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "paper_variant": "ungsl_beta_sensitivity",
             "dataset": "creditA", "beta": 0.95, "delta_eps": 0.0,
             "use_sfs": False, "use_phi": False, "fair_alpha_sp": 0.0,
             "fair_alpha_eo": 0.0, "fair_alpha_struct": 0.0},
            False,
        ),
        (
            "paper Section 6.3 rejects unprinted beta",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "paper_variant": "ungsl_beta_sensitivity",
             "dataset": "creditA", "beta": 0.3, "delta_eps": 0.0,
             "use_sfs": False, "use_phi": False, "fair_alpha_sp": 0.0,
             "fair_alpha_eo": 0.0, "fair_alpha_struct": 0.0},
            True,
        ),
        (
            "paper Section 6.3 rejects another dataset",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "paper_variant": "ungsl_beta_sensitivity",
             "dataset": "nba", "beta": 0.2, "delta_eps": 0.0,
             "use_sfs": False, "use_phi": False, "fair_alpha_sp": 0.0,
             "fair_alpha_eo": 0.0, "fair_alpha_struct": 0.0},
            True,
        ),
        (
            "paper Section 6.9 accepts CreditA offset grid",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "paper_variant": "ablation_offset_sensitivity",
             "dataset": "creditA", "delta_eps": 0.8},
            False,
        ),
        (
            "paper Section 6.9 rejects GermanA example drift",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "paper_variant": "ablation_offset_sensitivity",
             "dataset": "germanA", "delta_eps": 0.2},
            True,
        ),
        (
            "paper Section 6.9 rejects unprinted offset",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "paper_variant": "ablation_offset_sensitivity",
             "dataset": "Syn-2", "delta_eps": 0.4},
            True,
        ),
        (
            "paper Section 6.10 ratio seed must be an integer",
            "GRCN",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "minority_label_ratio": 0.4,
             "minority_ratio_seed": 42.5, "dataset": "creditA"},
            True,
        ),
    ]
    for label, backbone, values, should_error in schema_cases:
        observed = semantic_config_errors(
            backbone, values, explicit_keys=set(values)
        )
        if bool(observed) != should_error:
            errors.append(
                f"Config-schema contract failed ({label}): "
                + ("; ".join(observed) if observed else "expected an error")
            )

    for n_nodes, should_error in ((3000, False), (3001, True)):
        observed = semantic_config_errors(
            "IDGL",
            {"adv_weight": 0.1},
            explicit_keys={"adv_weight"},
            n_nodes=n_nodes,
        )
        if bool(observed) != should_error:
            errors.append(
                f"IDGL inferred scalable-path contract failed at n_nodes={n_nodes}: "
                + ("; ".join(observed) if observed else "expected an error")
            )

    for backbone, values, n_nodes, should_error in (
        (
            "PROSE",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "paper_square_max_nodes": 5000},
            5001,
            True,
        ),
        (
            "IDGL",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "scalable_run": True,
             "paper_square_max_nodes": 5000},
            5001,
            True,
        ),
        (
            "IDGL",
            {"paper_strict": True, "freeze_backbone": True,
             "backbone_pretrain_epochs": 1, "scalable_run": True,
             "paper_square_max_nodes": 5000},
            5000,
            False,
        ),
    ):
        observed = semantic_config_errors(
            backbone, values, explicit_keys=set(values), n_nodes=n_nodes
        )
        if bool(observed) != should_error:
            errors.append(
                f"Induced-square limit contract failed for {backbone} at "
                f"n_nodes={n_nodes}: "
                + ("; ".join(observed) if observed else "expected an error")
            )

    required_forbidden_fixed = {
        "config", "evaluate_test", "model_selection", "n_runs",
        "results_dir", "run_name", "checkpoint_dir", "device", "tuning_provenance",
    }
    missing_forbidden_fixed = sorted(
        required_forbidden_fixed - FORBIDDEN_FIXED_PARAMETER_KEYS
    )
    if missing_forbidden_fixed:
        errors.append(
            "Fixed-parameter contract permits tuner-overridden key(s): "
            + ", ".join(missing_forbidden_fixed)
        )
    unexpectedly_forbidden_fixed = sorted(
        {"beta", "entropy_runs"} & FORBIDDEN_FIXED_PARAMETER_KEYS
    )
    if unexpectedly_forbidden_fixed:
        errors.append(
            "Fixed-parameter contract rejects supported scientific key(s): "
            + ", ".join(unexpectedly_forbidden_fixed)
        )

    try:
        require_persisted_relative_path(REPO_ROOT / "dataset", "contract path")
    except ValueError:
        pass
    else:
        errors.append("Persisted-path contract accepted a repository-internal absolute path")
    try:
        _, relative_contract_path = require_persisted_relative_path(
            Path("dataset"), "contract path"
        )
        if relative_contract_path.as_posix() != "dataset":
            errors.append("Persisted-path contract changed a valid relative path")
    except ValueError as error:
        errors.append(f"Persisted-path contract rejected a valid relative path: {error}")

    parsed_config = {
        "adv_weight": 123.0,
        "backbone": "GRCN",
        "deterministic": False,
        "n_runs": 1,
        "seed": 42,
    }
    empty_manifest_sha256 = tuner_full_hash({})
    synthetic_result = {
        "schema_version": 2,
        "metadata": {
            "config_sha256": tuner_full_hash(parsed_config),
            "deterministic_requested": False,
            "evaluation_split": "validation",
            "run_seeds": [42],
        },
        "config": parsed_config,
        "provenance": {
            "config_input": {"sha256": "1" * 64},
            "source": {
                "sha256": empty_manifest_sha256,
                "file_count": 0,
                "files": {},
            },
            "dataset": {
                "sha256": empty_manifest_sha256,
                "file_count": 0,
                "files": {},
            },
        },
        "runs": [{"evaluation_split": "validation", "seed": 42}],
    }
    try:
        with tempfile.TemporaryDirectory() as temp_dir:
            synthetic_path = Path(temp_dir) / "trial.json"
            synthetic_path.write_bytes(json.dumps(synthetic_result).encode("utf-8"))
            try:
                read_trial_result(
                    synthetic_path,
                    expected_config={
                        "backbone": "GRCN",
                        "deterministic": False,
                        "n_runs": 1,
                        "seed": 42,
                    },
                    expected_config_file_sha256="0" * 64,
                    expected_source_sha256=empty_manifest_sha256,
                    expected_dataset_sha256=empty_manifest_sha256,
                )
            except ValueError as error:
                if "input config file hash differs" not in str(error):
                    errors.append(
                        "Input-config contract failed for the wrong reason: " + str(error)
                    )
            else:
                errors.append(
                    "Input-config contract accepted an unscheduled scientific key"
                )

            synthetic_result["metadata"]["run_seeds"] = []
            synthetic_path.write_bytes(json.dumps(synthetic_result).encode("utf-8"))
            try:
                read_trial_result(
                    synthetic_path,
                    expected_config={
                        "backbone": "GRCN",
                        "deterministic": False,
                        "n_runs": 1,
                        "seed": 42,
                    },
                    expected_config_file_sha256="1" * 64,
                    expected_source_sha256=empty_manifest_sha256,
                    expected_dataset_sha256=empty_manifest_sha256,
                )
            except ValueError as error:
                if "metadata run seeds differ" not in str(error):
                    errors.append(
                        "Run-seed contract failed for the wrong reason: " + str(error)
                    )
            else:
                errors.append("Run-seed contract accepted missing scheduled seeds")
    except OSError as error:
        errors.append(f"Cannot exercise tuner result contracts: {error}")

    train_path = REPO_ROOT / "train.py"
    try:
        tree = ast.parse(train_path.read_text(encoding="utf-8-sig"), filename=str(train_path))
        function = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "algorithm1_select"
        )
        module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
        namespace: dict[str, object] = {}
        exec(compile(module, str(train_path), "exec"), namespace)
        selector = namespace["algorithm1_select"]
        history = [
            {"epoch": 0, "acc": 100, "auc": 100, "f1": 100, "sp": 10, "eo": 10},
            {"epoch": 1, "acc": 90, "auc": 90, "f1": 90, "sp": 0.5, "eo": 0.5},
        ]
        selected = selector(history)
        if (
            selected.get("epoch") != 1
            or selected.get("algorithm1_selection_update_ratio") != 0.90
            or selected.get("algorithm1_fallback") is not False
        ):
            errors.append(
                "Algorithm1 contract failed: the 0.90 candidate was not selected "
                "after scanning the complete ratio schedule"
            )
    except (OSError, SyntaxError, StopIteration, TypeError, ValueError) as error:
        errors.append(f"Cannot exercise Algorithm1 contract: {error}")

    try:
        tree = ast.parse(
            train_path.read_text(encoding="utf-8-sig"), filename=str(train_path)
        )
        provenance_functions = [
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name in {"file_sha256", "verify_tuning_artifacts"}
        ]
        if len(provenance_functions) != 2:
            raise ValueError("provenance verification functions are missing")
        module = ast.fix_missing_locations(
            ast.Module(body=provenance_functions, type_ignores=[])
        )
        namespace = {"Path": Path, "hashlib": hashlib, "re": re}
        exec(compile(module, str(train_path), "exec"), namespace)
        verify_tuning_artifacts = namespace["verify_tuning_artifacts"]
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_root = Path(temp_dir)
            artifact_fields = (
                ("search_manifest", "search_manifest_sha256", "manifest.json"),
                (
                    "selected_trial_config",
                    "selected_input_config_file_sha256",
                    "trial.json",
                ),
                ("selected_result", "selected_result_sha256", "result.json"),
                ("trial_events", "trial_events_sha256", "events.jsonl"),
                ("leaderboard_json", "leaderboard_json_sha256", "leaderboard.json"),
                ("leaderboard_csv", "leaderboard_csv_sha256", "leaderboard.csv"),
            )
            provenance = {}
            for path_key, hash_key, filename in artifact_fields:
                artifact_path = temp_root / filename
                artifact_path.write_bytes(filename.encode("ascii"))
                provenance[path_key] = filename
                provenance[hash_key] = hashlib.sha256(
                    filename.encode("ascii")
                ).hexdigest()
            verify_tuning_artifacts(provenance, temp_root)
            (temp_root / "result.json").write_bytes(b"tampered")
            try:
                verify_tuning_artifacts(provenance, temp_root)
            except ValueError as error:
                if "differs from the validation-selected" not in str(error):
                    errors.append(
                        "Frozen-selection contract failed for the wrong reason: "
                        + str(error)
                    )
            else:
                errors.append("Frozen-selection contract accepted a changed winner")
    except (OSError, SyntaxError, TypeError, ValueError) as error:
        errors.append(f"Cannot exercise frozen-selection contracts: {error}")

    return len(schema_cases) + 13


def check_core_formula_contracts(errors: list[str]) -> int:
    """Guard the paper-specific tensor helpers without importing PyTorch.

    The full numerical checks live in ``scripts/test_core_formulas.py`` and
    run in the declared experiment environment.  This static contract keeps a
    release from silently dropping the paper normalization entry points or the
    sparse-union structure loss when the audit machine has no torch install.
    """
    checks = 0
    gcn_path = REPO_ROOT / "src" / "gcn.py"
    fairness_path = REPO_ROOT / "src" / "fairness_loss.py"
    test_path = REPO_ROOT / "scripts" / "test_core_formulas.py"
    try:
        gcn_tree = ast.parse(
            gcn_path.read_text(encoding="utf-8-sig"), filename=str(gcn_path)
        )
        gcn_functions = {
            node.name
            for node in ast.walk(gcn_tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        for required in ("normalize_paper_adj", "normalize_paper_adj_sparse"):
            checks += 1
            if required not in gcn_functions:
                errors.append(f"Core formula helper is missing: src/gcn.py::{required}")
        gcn_source = gcn_path.read_text(encoding="utf-8-sig")
        checks += 2
        if "add_self_loops=True" not in gcn_source:
            errors.append("Paper normalization does not explicitly add self-loops")
        if "strict_nonnegative=True" not in gcn_source:
            errors.append("Paper normalization lacks the non-negative adjacency guard")
    except (OSError, SyntaxError, UnicodeError) as error:
        errors.append(f"Cannot inspect paper normalization helpers: {error}")

    try:
        fairness_tree = ast.parse(
            fairness_path.read_text(encoding="utf-8-sig"), filename=str(fairness_path)
        )
        fairness_functions = {
            node.name
            for node in ast.walk(fairness_tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        checks += 1
        if "_squared_frobenius" not in fairness_functions:
            errors.append("Paper structure-loss helper is missing: src/fairness_loss.py")
        fairness_source = fairness_path.read_text(encoding="utf-8-sig")
        checks += 2
        if "torch.cat" not in fairness_source or ".coalesce()" not in fairness_source:
            errors.append("Sparse structure loss does not declare a coordinate-union path")
        if "must be on the same device" not in fairness_source:
            errors.append("Structure loss does not check adjacency device agreement")
    except (OSError, SyntaxError, UnicodeError) as error:
        errors.append(f"Cannot inspect paper structure-loss helper: {error}")

    checks += 1
    if not test_path.is_file():
        errors.append("Runtime core formula test is missing: scripts/test_core_formulas.py")
    return checks


def check_configs(errors: list[str]) -> int:
    files = sorted((REPO_ROOT / "configs").rglob("*.json"))
    allowed_keys = known_training_config_keys(errors)
    for path in files:
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            errors.append(f"JSON parse failed: {path.relative_to(REPO_ROOT)}: {error}")
            continue
        if not isinstance(value, dict):
            errors.append(f"JSON root is not an object: {path.relative_to(REPO_ROOT)}")
            continue
        is_search_space = "search_spaces" in path.parts
        if not is_search_space:
            unknown = sorted(set(value) - allowed_keys)
            if unknown:
                errors.append(
                    f"Unknown training config keys in {path.relative_to(REPO_ROOT)}: "
                    + ", ".join(unknown)
                )
            private = sorted(key for key in value if key.startswith("_"))
            if private:
                errors.append(
                    f"Internal training config keys in {path.relative_to(REPO_ROOT)}: "
                    + ", ".join(private)
                )
            for key in ("data_root", "entropy_dir", "results_dir", "dump_extra_path", "split_file"):
                raw_value = value.get(key)
                if raw_value is None:
                    continue
                if not isinstance(raw_value, str):
                    errors.append(
                        f"Non-string path key {key!r} in {path.relative_to(REPO_ROOT)}"
                    )
                    continue
                try:
                    require_persisted_relative_path(
                        Path(raw_value),
                        f"config key {key!r} in {path.relative_to(REPO_ROOT)}",
                    )
                except ValueError as error:
                    errors.append(str(error))
            backbone = normalized_backbone(value.get("backbone"))
            if value.get("backbone") != backbone or backbone not in RUNNABLE_BACKBONES:
                errors.append(f"Unsupported config backbone: {path.relative_to(REPO_ROOT)}")
            else:
                for error in semantic_config_errors(
                    backbone, value, explicit_keys=set(value)
                ):
                    errors.append(f"Invalid config {path.relative_to(REPO_ROOT)}: {error}")
            if value.get("dataset") not in BUNDLED_DATASETS:
                errors.append(f"Unbundled config dataset: {path.relative_to(REPO_ROOT)}")
        if is_search_space:
            allowed_fields = {"backbone", "description", "fixed_parameters", "parameters"}
            unknown_fields = sorted(set(value) - allowed_fields)
            if unknown_fields:
                errors.append(
                    f"Unknown search-space fields in {path.relative_to(REPO_ROOT)}: "
                    + ", ".join(unknown_fields)
                )
            backbone_value = value.get("backbone")
            backbone = normalized_backbone(backbone_value)
            if backbone_value != backbone or backbone not in RUNNABLE_BACKBONES:
                errors.append(f"Unsupported search-space backbone: {path.relative_to(REPO_ROOT)}")
            parameters = value.get("parameters")
            fixed = value.get("fixed_parameters", {})
            if not isinstance(fixed, dict):
                errors.append(f"Invalid fixed parameters: {path.relative_to(REPO_ROOT)}")
                fixed = {}
            if not isinstance(parameters, dict) or not parameters:
                errors.append(f"Invalid search-space parameters: {path.relative_to(REPO_ROOT)}")
            else:
                unknown = sorted(set(parameters) - allowed_keys)
                if unknown:
                    errors.append(
                        f"Unknown search keys in {path.relative_to(REPO_ROOT)}: "
                        + ", ".join(unknown)
                    )
                reserved = sorted(set(parameters) & RESERVED_SEARCH_KEYS)
                if reserved:
                    errors.append(
                        f"Reserved control keys in {path.relative_to(REPO_ROOT)}: "
                        + ", ".join(reserved)
                    )
                private = sorted(key for key in parameters if key.startswith("_"))
                if private:
                    errors.append(
                        f"Internal search keys in {path.relative_to(REPO_ROOT)}: "
                        + ", ".join(private)
                    )
                for key, choices in parameters.items():
                    if not isinstance(choices, list) or not choices:
                        errors.append(
                            f"Search key {key!r} has no candidate list in "
                            f"{path.relative_to(REPO_ROOT)}"
                        )
                unknown_fixed = sorted(set(fixed) - allowed_keys)
                if unknown_fixed:
                    errors.append(
                        f"Unknown fixed keys in {path.relative_to(REPO_ROOT)}: "
                        + ", ".join(unknown_fixed)
                    )
                private_fixed = sorted(key for key in fixed if key.startswith("_"))
                if private_fixed:
                    errors.append(
                        f"Internal fixed keys in {path.relative_to(REPO_ROOT)}: "
                        + ", ".join(private_fixed)
                    )
                forbidden_fixed = sorted(
                    set(fixed) & FORBIDDEN_FIXED_PARAMETER_KEYS
                )
                if forbidden_fixed:
                    errors.append(
                        f"Tuner-overridden fixed keys in {path.relative_to(REPO_ROOT)}: "
                        + ", ".join(forbidden_fixed)
                    )
                overlap = sorted(set(fixed) & set(parameters))
                if overlap:
                    errors.append(
                        f"Fixed/searched key overlap in {path.relative_to(REPO_ROOT)}: "
                        + ", ".join(overlap)
                    )

                if (
                    backbone_value == backbone
                    and backbone in RUNNABLE_BACKBONES
                    and all(isinstance(choices, list) and choices for choices in parameters.values())
                ):
                    parameter_names = sorted(parameters)
                    for combination in itertools.product(
                        *(parameters[key] for key in parameter_names)
                    ):
                        candidate = fixed.copy()
                        candidate.update(dict(zip(parameter_names, combination)))
                        semantic_errors = semantic_config_errors(
                            backbone,
                            candidate,
                            explicit_keys=set(fixed) | set(parameter_names),
                        )
                        if semantic_errors:
                            errors.append(
                                f"Invalid search candidate in {path.relative_to(REPO_ROOT)}: "
                                + "; ".join(semantic_errors)
                            )
                            break
    return len(files)


def check_markdown_links(errors: list[str]) -> int:
    files = sorted(REPO_ROOT.rglob("*.md"))
    for path in files:
        text = path.read_text(encoding="utf-8")
        for raw_target in MARKDOWN_LINK_RE.findall(text):
            target = raw_target.strip().strip("<>").split("#", 1)[0]
            if not target or target.startswith(("http://", "https://", "mailto:")):
                continue
            resolved = (path.parent / target).resolve()
            if not resolved.exists():
                errors.append(
                    f"Broken Markdown link: {path.relative_to(REPO_ROOT)} -> {raw_target}"
                )
    return len(files)


def check_public_text(errors: list[str], extra_roots: list[Path]) -> int:
    roots = [
        REPO_ROOT / name
        for name in (
            "artifacts",
            "configs",
            "docs",
            "models",
            "protocol",
            "scripts",
            "src",
        )
    ]
    files = [path for path in REPO_ROOT.iterdir() if path.is_file()]
    files.extend([
        REPO_ROOT / "dataset" / "README.md",
        REPO_ROOT / "dataset" / "checksums.sha256",
        REPO_ROOT / "results" / "README.md",
    ])
    for root in roots:
        if root.exists():
            files.extend(path for path in root.rglob("*") if path.is_file())
    for raw_root in extra_roots:
        root = raw_root.resolve() if raw_root.is_absolute() else (REPO_ROOT / raw_root).resolve()
        try:
            root.relative_to(REPO_ROOT)
        except ValueError:
            errors.append(f"Public scan path is outside the repository: {raw_root}")
            continue
        if root.is_file():
            files.append(root)
        elif root.is_dir():
            files.extend(path for path in root.rglob("*") if path.is_file())
        else:
            errors.append(f"Public scan path does not exist: {raw_root}")

    checked = 0
    for path in sorted(set(files)):
        if path.suffix.lower() not in {
            ".md", ".py", ".json", ".txt", ".yml", ".yaml", ".csv", ".log",
            ".jsonl", ".sha256", ".toml", ".ini", ".cfg", ".sh", ".ps1",
        }:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeError as error:
            errors.append(
                f"Cannot decode public text file {path.relative_to(REPO_ROOT)}: {error}"
            )
            continue
        except OSError as error:
            errors.append(
                f"Cannot read public text file {path.relative_to(REPO_ROOT)}: {error}"
            )
            continue
        checked += 1
        if EMAIL_RE.search(text):
            errors.append(f"Possible email in public file: {path.relative_to(REPO_ROOT)}")
        # The validator source necessarily contains literal path-detection
        # regexes, which would otherwise match their own escaped UNC branch.
        # The release checker contains literal path/credential regexes by
        # design; scanning those literals as if they were leaked paths would
        # make every clean checkout fail its own validator.
        scanner_sources = {Path(__file__).resolve(), (REPO_ROOT / "scripts" / "release_check.py").resolve()}
        if path.resolve() not in scanner_sources and ABSOLUTE_PATH_RE.search(text):
            errors.append(f"Possible local absolute path: {path.relative_to(REPO_ROOT)}")
    return checked


def check_dasfaa_alignment(errors: list[str]) -> int:
    """Validate DASFAA schedules and the revised table/SFS contracts."""
    checks = 0
    expected_variants = [
        "UnGSL", "w/o offset", "w/o phi", "w/o SFS", "w/o Lfair",
        "w/o Lstruct", "per-group epsilon", "SFS (all)", "Full",
    ]
    try:
        from run_paper import config_for_cell, load_manifest, table2_cells, table5_cells

        generated = 0
        for method in ("UnGSL", "FairU-GSL"):
            _path, manifest = load_manifest("table2")
            for cell in table2_cells(manifest, method):
                config, _unresolved = config_for_cell(manifest, cell)
                generated += 1
                if config.get("sfs_scope") != "same":
                    errors.append(f"Table 2 main/control cell escaped same-group SFS: {cell}")
                if config["backbone"] == "GRCN" \
                        and config.get("skip_graph_learning") is not False:
                    errors.append(f"Strict GRCN schedule enables observed fallback: {cell}")
        checks += 1
        if generated != 86:
            errors.append(f"Table 2 generated {generated} configs; expected 86")

        _path, manifest5 = load_manifest("table5")
        variants = list(manifest5["protocol"]["variant_overrides"])
        checks += 1
        if variants != expected_variants:
            errors.append(f"Table 5 variant order/content differs from DASFAA: {variants}")
        generated5 = 0
        for cell in table5_cells(manifest5, None):
            config, _unresolved = config_for_cell(manifest5, cell)
            generated5 += 1
            expected_scope = "all" if cell["method"] == "SFS (all)" else "same"
            if config.get("sfs_scope") != expected_scope:
                errors.append(f"Wrong SFS scope for Table 5 cell {cell}: {config.get('sfs_scope')}")
        checks += 1
        if generated5 != 27:
            errors.append(f"Table 5 generated {generated5} configs; expected 27")
    except (ImportError, KeyError, OSError, TypeError, ValueError) as error:
        errors.append(f"Cannot validate generated DASFAA schedules: {error}")

    try:
        with (REPO_ROOT / "protocol" / "table5_reference.csv").open(
            "r", encoding="utf-8-sig", newline=""
        ) as stream:
            rows = list(csv.DictReader(stream))
        checks += 2
        if len(rows) != 27 or {row["variant"] for row in rows} != set(expected_variants):
            errors.append("Table 5 reference CSV does not contain the nine DASFAA rows per dataset")
        if any(row["status"] != "reference" for row in rows):
            errors.append("Table 5 reference values must remain reference-only, not raw results")
    except (OSError, KeyError, csv.Error) as error:
        errors.append(f"Cannot inspect Table 5 reference CSV: {error}")

    try:
        expected = json.loads(
            (REPO_ROOT / "protocol" / "table3_expected.json").read_text(encoding="utf-8")
        )
        controlled = expected["controlled_comparison"]
        significance = expected["section_6_4_significance"]
        checks += 4
        if controlled["backbone"] != "GRCN" or controlled["beta_grid"] != [
            0.01, 0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95
        ]:
            errors.append("DASFAA Table 3 beta* grid/backbone contract is incorrect")
        if significance.get("n_pairs") != 43 or significance.get("n_seeds_per_pair_method") != 5:
            errors.append("Section 6.4 requires 43 pairs and five seeds per pair/method")
        for metric, expected_change in (("acc", 2.23), ("sp", 3.65), ("eo", 3.80)):
            if significance["metrics"][metric].get("median_change") != expected_change:
                errors.append(f"Section 6.4 {metric} median improvement is mistranscribed")
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as error:
        errors.append(f"Cannot inspect Table 3/Section 6.4 contract: {error}")

    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    protocol_readme = (REPO_ROOT / "protocol" / "README.md").read_text(encoding="utf-8")
    export_source = (REPO_ROOT / "scripts" / "export_graph.py").read_text(encoding="utf-8")
    for label, text in (("README", readme), ("protocol README", protocol_readme)):
        checks += 2
        if "DASFAA 2027" not in text or "WSDM 2027" in text:
            errors.append(f"{label} does not identify the current DASFAA 2027 protocol")
        if "does not contain a boxed" in text or "approximation, not" in text:
            errors.append(f"{label} retains obsolete Algorithm 1 or strict-anchor language")
    checks += 2
    if '"paper": "DASFAA 2027 FairU-GSL"' not in export_source:
        errors.append("Graph export metadata is not marked DASFAA 2027")
    if "A square refined return is already the post-FairU paper structure" not in export_source:
        errors.append("Graph export lacks the square-post-FairU priority guard")

    feature_dimensions = "95, 17, 12, 26, 265, 276, 48, 48"
    for label, relative in (
        ("dataset README", "dataset/README.md"),
        ("dataset provenance", "dataset/PROVENANCE.md"),
    ):
        text = (REPO_ROOT / relative).read_text(encoding="utf-8")
        checks += 1
        if feature_dimensions not in text or any(
            obsolete in text
            for obsolete in ("original Table 1", "includes the sensitive column")
        ):
            errors.append(f"{label} does not use the current post-exclusion Table 1 feature counts")
    table2_source = (REPO_ROOT / "protocol" / "table2_manifest.json").read_text(encoding="utf-8")
    checks += 1
    if "post-exclusion predictor dimension" not in table2_source \
            or "95/17/12/26/265/276/48/48" not in table2_source:
        errors.append("Table 2 manifest retains an obsolete Table 1 feature-count convention")
    return checks


def check_datasets(errors: list[str]) -> None:
    command = [sys.executable, "-B", str(REPO_ROOT / "scripts" / "summarize_datasets.py"), "--check"]
    completed = subprocess.run(
        command,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if completed.returncode != 0:
        detail = (completed.stdout + completed.stderr).strip()
        errors.append(f"Dataset validation failed: {detail}")


def check_dataset_checksums(errors: list[str]) -> int:
    manifest = REPO_ROOT / "dataset" / "checksums.sha256"
    dataset_root = (REPO_ROOT / "dataset").resolve()
    checked = 0
    listed_paths: set[str] = set()
    try:
        lines = manifest.read_text(encoding="ascii").splitlines()
    except OSError as error:
        errors.append(f"Cannot read dataset checksum manifest: {error}")
        return checked

    for line_number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        parts = line.split(None, 1)
        if len(parts) != 2 or not re.fullmatch(r"[0-9a-f]{64}", parts[0]):
            errors.append(f"Malformed checksum line {line_number}")
            continue
        expected, relative = parts[0], parts[1].strip()
        path = (REPO_ROOT / relative).resolve()
        try:
            path.relative_to(REPO_ROOT)
        except ValueError:
            errors.append(f"Checksum path escapes repository: {relative}")
            continue
        try:
            path.relative_to(dataset_root)
        except ValueError:
            errors.append(f"Checksum path is outside dataset/: {relative}")
            continue
        normalized = path.relative_to(REPO_ROOT).as_posix()
        if normalized in listed_paths:
            errors.append(f"Duplicate checksum path: {normalized}")
            continue
        listed_paths.add(normalized)
        if not path.is_file():
            errors.append(f"Checksum path is missing: {relative}")
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            errors.append(f"Checksum mismatch: {relative}")
        checked += 1

    actual_paths = {
        path.relative_to(REPO_ROOT).as_posix()
        for path in dataset_root.rglob("*")
        if path.is_file() and path.parent != dataset_root
    }
    for missing in sorted(actual_paths - listed_paths):
        errors.append(f"Dataset file is missing from checksum manifest: {missing}")
    for extra in sorted(listed_paths - actual_paths):
        errors.append(f"Checksum manifest entry is not a dataset payload: {extra}")
    return checked


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-data", action="store_true", help="Skip the slower dataset scan")
    parser.add_argument(
        "--scan-path",
        action="append",
        default=[],
        type=Path,
        help="Also scan a repository-relative result or tuning bundle for path/email leaks",
    )
    args = parser.parse_args()

    errors: list[str] = []
    python_count = check_python_ast(errors)
    contract_count = check_protocol_contracts(errors)
    contract_count += check_core_formula_contracts(errors)
    contract_count += check_dasfaa_alignment(errors)
    config_count = check_configs(errors)
    markdown_count = check_markdown_links(errors)
    text_count = check_public_text(errors, args.scan_path)
    checksum_count = 0
    if not args.skip_data:
        check_datasets(errors)
        checksum_count = check_dataset_checksums(errors)

    if errors:
        print("Artifact validation failed:")
        for error in errors:
            print(f"- {error}")
        return 1

    data_status = "skipped" if args.skip_data else f"passed ({checksum_count} hashes)"
    print(
        f"Artifact validation passed: {python_count} Python files, "
        f"{config_count} JSON configs, {markdown_count} Markdown files, "
        f"{text_count} public text files, {contract_count} protocol contracts; "
        f"dataset check {data_status}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
