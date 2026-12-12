#!/usr/bin/env python3
"""Materialize and optionally run the manuscript's Table 2/Table 5 cells.

This runner is intentionally conservative.  A paper manifest describes the
scientific protocol, while a resolved JSON config records the backbone-specific
choices selected on validation data.  The runner can always emit a complete
schedule and exact commands.  It executes only when every requested cell has a
resolved configuration and the caller explicitly passes ``--execute``.

No test score is used to choose a configuration here.  Hyperparameter search
must be performed first with ``scripts/tune.py`` (or an externally reviewed
search record), then the resulting values should be copied into the resolved
config and its provenance recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_ROOT = REPO_ROOT / "protocol"
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from config_schema import (  # noqa: E402
    effective_config,
    normalized_paper_variant,
    semantic_config_errors,
)
DATASET_NAMES = {
    "NBA": "nba",
    "BailA": "bailA",
    "CreditA": "creditA",
    "GermanA": "germanA",
    "Pokec_n": "pokec_n",
    "Pokec_z": "pokec_z",
    "Syn-1": "syn1",
    "Syn-2": "syn2",
}

# Stable machine-readable IDs for the manuscript's Table 5 labels.  ``Full``
# is the main FairU-GSL protocol, so it deliberately receives ``main`` rather
# than an ambiguous free-form/ablation name.
TABLE5_VARIANT_IDS = {
    "UnGSL": "ungsl_control",
    "w/o phi": "ablation_wo_phi",
    "w/o SFS": "ablation_wo_sfs",
    "w/o offset": "ablation_wo_offset",
    "w/o Lfair": "ablation_wo_lfair",
    "w/o Lstruct": "ablation_wo_lstruct",
    "SFS (all)": "ablation_sfs_all",
    "per-group epsilon": "ablation_per_group_epsilon",
    "Full": "main",
}
COMMON_DEFAULTS: dict[str, Any] = {
    "data_root": "dataset/",
    "n_epochs": 500,
    "n_runs": 5,
    "seed": 42,
    "dropout": 0.5,
    "lr": 0.01,
    "lr_graph": 0.01,
    "weight_decay": 0.0005,
    "init_value": 0.5,
    "beta": 0.1,
    "ungsl_lr": 0.001,
    "fair_lr": 0.001,
    "lambda_init": 0.0,
    "fair_alpha_sp": 1.0,
    "fair_alpha_eo": 1.0,
    "fair_alpha_struct": 0.5,
    "fair_alpha_max": 1.0,
    # The paper gives the sigmoid form but not numeric kappa/t0 values.  These
    # are current implementation defaults and remain marked unresolved below.
    "fair_curriculum_kappa": 10.0,
    "fair_curriculum_t0": 0.5,
    "entropy_runs": 3,
    "entropy_epochs": 200,
    "entropy_lr": 0.01,
    "entropy_seed": 42,
    "tau": 2.0,
    "delta_eps": 0.2,
    "use_sfs": True,
    "sfs_scope": "same",
    "use_phi": True,
    "model_selection": "paper",
    "evaluate_test": True,
    "deterministic": False,
    "class_weight_strength": 0.0,
    "adv_weight": 0.0,
    "fair_cl_weight": 0.0,
    "cf_weight": 0.0,
    "threshold_scope": "node",
    # The paper freezes S and U during FairU optimization.  The manuscript
    # does not state the stage-1 epoch budget; 200 is a materialization
    # placeholder and remains unresolved until the archived search record is
    # supplied.
    "paper_strict": True,
    "freeze_backbone": True,
    "backbone_pretrain_epochs": 200,
}
BACKBONE_DEFAULTS: dict[str, dict[str, Any]] = {
    # ``k`` and ``fusion_ratio`` are consumed by the GRCN learner.  Keeping
    # them here prevents a PROSE/IDGL/etc. schedule from advertising inactive
    # parser defaults as if they were scientific settings.
    "GRCN": {
        "n_hidden": 64, "k": 20, "fusion_ratio": 0.5,
        "skip_graph_learning": False,
    },
    "PROGNN": {"n_hidden": 64},
    "PROSE": {"n_hidden": 64, "paper_square_max_nodes": 5000},
    "IDGL": {"n_hidden": 64, "paper_square_max_nodes": 5000},
    "SLAPS": {"n_hidden": 64, "k": 20, "fusion_ratio": 0.5},
    # The checked-in paper schedule historically used k=20 for SUBLIME; it is
    # a backbone-local KNN setting, not a global FairU parameter.
    "SUBLIME": {"n_hidden": 64, "k": 20},
}


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def load_manifest(table: str) -> tuple[Path, dict[str, Any]]:
    filename = {"table2": "table2_manifest.json", "table5": "table5_manifest.json"}[table]
    path = PROTOCOL_ROOT / filename
    manifest = load_json(path)
    if manifest.get("table") != ("Table 2" if table == "table2" else "Table 5"):
        raise ValueError(f"unexpected table marker in {path}")
    return path, manifest


def table2_cells(manifest: dict[str, Any], method: str) -> list[dict[str, Any]]:
    cells = []
    for cell in manifest.get("cells", []):
        if not isinstance(cell, dict):
            raise ValueError("Table 2 cells must be objects")
        if cell.get("status") != "feasible":
            continue
        cells.append({
            "dataset": cell["dataset"],
            "backbone": cell["backbone"],
            "method": method,
            "status": "scheduled",
        })
    return cells


def table5_cells(manifest: dict[str, Any], variant: str | None) -> list[dict[str, Any]]:
    protocol = manifest.get("protocol", {})
    variants = list(protocol.get("variant_overrides", {}))
    selected = [variant] if variant else variants
    unknown = sorted(set(selected) - set(variants))
    if unknown:
        raise ValueError("unknown Table 5 variant(s): " + ", ".join(unknown))
    cells = []
    for row in manifest.get("rows", []):
        for item in selected:
            cells.append({
                "dataset": row["dataset"],
                "backbone": protocol["backbone"],
                "method": item,
                "status": "scheduled",
            })
    return cells


def config_for_cell(manifest: dict[str, Any], cell: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    table = manifest["table"]
    protocol = manifest["protocol"]
    config = dict(COMMON_DEFAULTS)
    backbone = str(cell["backbone"]).upper()
    config.update(BACKBONE_DEFAULTS.get(backbone, {}))
    config["backbone"] = backbone
    config["dataset"] = DATASET_NAMES.get(cell["dataset"], cell["dataset"])
    if table == "Table 2":
        config["paper_variant"] = (
            "main" if cell["method"] == "FairU-GSL" else "ungsl_control"
        )
    else:
        try:
            config["paper_variant"] = TABLE5_VARIANT_IDS[cell["method"]]
        except KeyError as error:
            raise ValueError(
                f"no paper_variant mapping for Table 5 label {cell['method']!r}"
            ) from error
    unresolved: list[str] = [
        "backbone-specific public hyperparameters",
        "validation-selected hyperparameters",
        "paper seed identifiers (the manuscript only says five seeds)",
        "stage-1 backbone_pretrain_epochs (not printed in manuscript)",
    ]
    if table == "Table 2":
        fixed = protocol.get("fairu_fixed", {})
        two_stage = protocol.get("two_stage", {})
        # The training entry point refuses to call a run paper-faithful unless
        # this explicit contract is present.  A missing manifest field is
        # treated as the conservative value, while a resolved config is still
        # checked below and must carry the key itself.
        config["paper_strict"] = bool(two_stage.get("paper_strict", True))
        if "freeze_backbone" in two_stage:
            config["freeze_backbone"] = bool(two_stage["freeze_backbone"])
        if "backbone_pretrain_epochs" in two_stage:
            config["backbone_pretrain_epochs"] = int(two_stage["backbone_pretrain_epochs"])
        config["tau"] = fixed.get("tau", 2.0)
        config["beta"] = fixed.get("beta", 0.1)
        config["delta_eps"] = fixed.get("delta_eps", 0.2)
        config["use_sfs"] = bool(fixed.get("stochastic_floor_sampling", True))
        config["sfs_scope"] = fixed.get("sfs_scope", "same")
        config["use_phi"] = bool(fixed.get("edge_local_phi", True))
        for key in ("fair_alpha_sp", "fair_alpha_eo", "fair_alpha_struct"):
            if key in fixed:
                config[key] = fixed[key]
        for key in ("fair_curriculum_kappa", "fair_curriculum_t0"):
            if key in fixed:
                config[key] = fixed[key]
        unresolved.extend(str(item) for item in fixed.get("unresolved", []))
        overrides = protocol.get("baseline_overrides", {}).get(cell["method"], {})
        # Manifest uses scientific names; current train.py uses these CLI keys.
        mapping = {
            "stochastic_floor_sampling": "use_sfs",
            "edge_local_phi": "use_phi",
        }
        for key, value in overrides.items():
            config[mapping.get(key, key)] = value
    else:
        two_stage = protocol.get("two_stage", {})
        config["paper_strict"] = bool(two_stage.get("paper_strict", True))
        if "freeze_backbone" in two_stage:
            config["freeze_backbone"] = bool(two_stage["freeze_backbone"])
        if "backbone_pretrain_epochs" in two_stage:
            config["backbone_pretrain_epochs"] = int(two_stage["backbone_pretrain_epochs"])
        full = protocol.get("full_parameters", {})
        config.update({
            "tau": full.get("tau", 2.0),
            "beta": full.get("beta", 0.1),
            "delta_eps": full.get("delta_eps", 0.2),
            "use_sfs": bool(full.get("stochastic_floor_sampling", True)),
            "sfs_scope": full.get("sfs_scope", "same"),
            "use_phi": bool(full.get("edge_local_phi", True)),
        })
        for key in ("fair_alpha_sp", "fair_alpha_eo", "fair_alpha_struct"):
            if key in full:
                config[key] = full[key]
        overrides = protocol.get("variant_overrides", {}).get(cell["method"], {})
        mapping = {
            "stochastic_floor_sampling": "use_sfs",
            "edge_local_phi": "use_phi",
        }
        for key, value in overrides.items():
            config[mapping.get(key, key)] = value
        if "threshold_scope" in overrides:
            config["threshold_scope"] = overrides["threshold_scope"]
        # Table 5 includes an explicitly named UnGSL control.
        if cell["method"] == "UnGSL":
            unresolved.append("verified vanilla UnGSL implementation path")
    # Materialization starts from shared parser defaults for readability, but
    # inactive backbone-owned keys must not be persisted as if they were
    # scientific settings for another adapter.
    config = effective_config(config)
    semantic_errors = semantic_config_errors(
        backbone, config, explicit_keys=set(config)
    )
    if semantic_errors:
        raise ValueError(
            f"generated {table} config for {cell['dataset']}/{backbone}/"
            f"{cell['method']} violates the schema: " + "; ".join(semantic_errors)
        )
    return config, sorted(set(unresolved))


def safe_name(value: str) -> str:
    result = "".join(char if char.isalnum() or char in "._-" else "-" for char in value)
    return result.strip("-") or "cell"


def repo_display(path: Path) -> str:
    """Render a path without persisting a machine-specific absolute prefix."""
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return "<external>"


def expected_variant_for_cell(cell: dict[str, Any]) -> str:
    """Return the canonical protocol marker expected for a schedule cell."""
    method = str(cell.get("method", ""))
    if method in {"FairU-GSL", "FairU", "Ours"}:
        return "main"
    if method in {"UnGSL", "UnGSL control"}:
        return "ungsl_control"
    if method in TABLE5_VARIANT_IDS:
        return TABLE5_VARIANT_IDS[method]
    raise ValueError(f"no paper_variant mapping for schedule method {method!r}")


def write_json(path: Path, value: Any) -> str:
    payload = (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return sha256_bytes(payload)


def resolved_candidate(root: Path, cell: dict[str, Any], table: str) -> tuple[Path, Path] | None:
    """Find a user-supplied resolved config and its required provenance sidecar."""
    cell_id = "-".join((table, safe_name(cell["dataset"]), safe_name(cell["backbone"]), safe_name(cell["method"])))
    candidates = (
        root / f"{cell_id}.json",
        root / table / safe_name(cell["dataset"]) / safe_name(cell["backbone"]) / f"{safe_name(cell['method'])}.json",
    )
    for config_path in candidates:
        if config_path.is_file():
            sidecar = config_path.with_suffix(".provenance.json")
            return config_path, sidecar
    return None


def load_resolved(path: Path, sidecar: Path, cell: dict[str, Any]) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """Load a resolved config only when its explicit sidecar says it is ready."""
    config = load_json(path)
    if not sidecar.is_file():
        return config, ["missing resolved-config provenance sidecar"], {"path": repo_display(path)}
    provenance = load_json(sidecar)
    if provenance.get("status") != "resolved":
        return config, ["resolved-config sidecar status is not 'resolved'"], {"path": repo_display(path), "sidecar": repo_display(sidecar)}
    if str(config.get("dataset", "")).lower() != DATASET_NAMES.get(cell["dataset"], cell["dataset"]).lower():
        raise ValueError(f"resolved config {path} dataset does not match {cell['dataset']}")
    if str(config.get("backbone", "")).upper() != str(cell["backbone"]).upper():
        raise ValueError(f"resolved config {path} backbone does not match {cell['backbone']}")
    expected_variant = expected_variant_for_cell(cell)
    try:
        observed_variant = normalized_paper_variant(config.get("paper_variant"))
    except ValueError as error:
        raise ValueError(
            f"resolved config {path} has invalid paper_variant: {error}"
        ) from error
    if observed_variant != expected_variant:
        raise ValueError(
            f"resolved config {path} paper_variant={observed_variant!r} does not "
            f"match schedule cell ({expected_variant!r})"
        )
    contract_errors: list[str] = []
    if config.get("paper_strict") is not True:
        contract_errors.append("resolved config must set paper_strict=true")
    if config.get("freeze_backbone") is not True:
        contract_errors.append("resolved config must set freeze_backbone=true")
    pretrain_epochs = config.get("backbone_pretrain_epochs")
    if (
        isinstance(pretrain_epochs, bool)
        or not isinstance(pretrain_epochs, int)
        or pretrain_epochs < 1
    ):
        contract_errors.append(
            "resolved config must set integer backbone_pretrain_epochs >= 1"
        )
    required = ("validation_search_manifest", "source_commit", "config_sha256")
    missing = [key for key in required if not provenance.get(key)]
    if missing:
        contract_errors.append("resolved sidecar missing: " + ", ".join(missing))
    else:
        if str(provenance.get("config_sha256")) != sha256_bytes(path.read_bytes()):
            contract_errors.append(
                "resolved sidecar config_sha256 does not match the exact config bytes"
            )
    schema_errors = semantic_config_errors(
        str(config.get("backbone", "")).upper(),
        config,
        explicit_keys=set(config),
    )
    contract_errors.extend("resolved config schema: " + item for item in schema_errors)
    if contract_errors:
        return config, contract_errors, {"path": repo_display(path), "sidecar": repo_display(sidecar)}
    return config, [], {
        "path": repo_display(path),
        "sidecar": repo_display(sidecar),
        "sidecar_sha256": sha256_bytes(sidecar.read_bytes()),
        "source_commit": provenance.get("source_commit"),
        "validation_search_manifest": provenance.get("validation_search_manifest"),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", choices=("table2", "table5"), required=True)
    parser.add_argument("--method", help="Table 2 method: UnGSL or FairU-GSL")
    parser.add_argument("--variant", help="Table 5 variant; omit to schedule all variants")
    parser.add_argument("--dataset", action="append", help="restrict to one or more paper dataset names")
    parser.add_argument("--backbone", action="append", help="restrict to one or more backbones")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/paper_runs"))
    parser.add_argument("--resolved-config-dir", type=Path, help="directory containing reviewed configs plus .provenance.json sidecars")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--dry-run", action="store_true", help="materialize schedule without executing (default)")
    parser.add_argument("--execute", action="store_true", help="run train.py after materialization")
    parser.add_argument("--allow-unresolved", action="store_true", help="emit unresolved configs; never permits --execute")
    args = parser.parse_args(argv)
    if args.table == "table2":
        if args.method is None:
            parser.error("--method is required for --table table2")
        method_key = args.method.strip().lower().replace("_", "-")
        method = "FairU-GSL" if method_key in {"fairu", "fairu-gsl", "ours"} else "UnGSL" if method_key in {"ungsl", "un-gsl", "baseline"} else None
        if method is None:
            parser.error("--method must be UnGSL or FairU-GSL")
    else:
        if args.method:
            parser.error("--method is only valid for Table 2")
        method = None
    try:
        manifest_path, manifest = load_manifest(args.table)
        cells = table2_cells(manifest, method) if args.table == "table2" else table5_cells(manifest, args.variant)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    allowed_datasets = set(args.dataset or [])
    allowed_backbones = {item.upper() for item in (args.backbone or [])}
    if allowed_datasets:
        cells = [cell for cell in cells if cell["dataset"] in allowed_datasets]
    if allowed_backbones:
        cells = [cell for cell in cells if cell["backbone"].upper() in allowed_backbones]
    if not cells:
        parser.error("filters selected no cells")
    output_dir = args.output_dir if args.output_dir.is_absolute() else REPO_ROOT / args.output_dir
    output_dir = output_dir.resolve()
    try:
        output_dir.relative_to(REPO_ROOT)
    except ValueError:
        parser.error("--output-dir must be inside the repository so configs contain relative paths")
    schedule: list[dict[str, Any]] = []
    unresolved_cells: list[str] = []
    resolved_root = None
    if args.resolved_config_dir:
        resolved_root = args.resolved_config_dir if args.resolved_config_dir.is_absolute() else REPO_ROOT / args.resolved_config_dir
        resolved_root = resolved_root.resolve()
        if not resolved_root.is_dir():
            parser.error(f"--resolved-config-dir is not a directory: {resolved_root}")
    for index, cell in enumerate(cells, start=1):
        config, unresolved = config_for_cell(manifest, cell)
        cell_id = "-".join((args.table, safe_name(cell["dataset"]), safe_name(cell["backbone"]), safe_name(cell["method"])))
        resolved_info: dict[str, Any] = {}
        if resolved_root is not None:
            candidate = resolved_candidate(resolved_root, cell, args.table)
            if candidate is None:
                unresolved.append("no matching resolved config in --resolved-config-dir")
            else:
                try:
                    config, resolved_unresolved, resolved_info = load_resolved(candidate[0], candidate[1], cell)
                except (OSError, ValueError) as error:
                    parser.error(str(error))
                unresolved = resolved_unresolved
        config["run_name"] = cell_id
        config["results_dir"] = (output_dir / "results").relative_to(REPO_ROOT).as_posix()
        config_path = output_dir / "configs" / f"{cell_id}.json"
        config_hash = write_json(config_path, config)
        # Keep the materialized command portable and anonymous.  Embedding
        # ``sys.executable`` would leak a workstation-specific absolute path
        # into the public schedule.
        command = ["python", "-B", "train.py", "--config", config_path.relative_to(REPO_ROOT).as_posix(), "--device", args.device]
        record = {
            "index": index,
            **cell,
            "cell_id": cell_id,
            "config": config_path.relative_to(REPO_ROOT).as_posix(),
            "config_sha256": config_hash,
            "command": command,
            "command_shell": shlex.join(command),
            "unresolved": unresolved,
            "resolved_provenance": resolved_info,
            "status": "unresolved" if unresolved else "ready",
        }
        schedule.append(record)
        if unresolved:
            unresolved_cells.append(cell_id)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_bytes = manifest_path.read_bytes()
    schedule_payload = {
        "schema_version": 1,
        "artifact_type": "materialized_paper_schedule",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "table": manifest["table"],
        "source_manifest": manifest_path.relative_to(REPO_ROOT).as_posix(),
        "source_manifest_sha256": sha256_bytes(manifest_bytes),
        "runtime": {"python": platform.python_version(), "platform": platform.platform()},
        "execution": {"device": args.device, "requested": bool(args.execute), "test_isolation": "train.py evaluate_test=true only after validation config is frozen"},
        "cells": schedule,
    }
    schedule_path = output_dir / "schedule.json"
    write_json(schedule_path, schedule_payload)
    print(f"Materialized {len(schedule)} cells in {schedule_path.relative_to(REPO_ROOT).as_posix()}")
    if unresolved_cells:
        print(f"Unresolved cells: {len(unresolved_cells)} (expected until validation search records are supplied)")
    if not args.execute:
        print("Dry-run only. Pass --execute after resolving every cell and reviewing schedule.json.")
        return 0
    if unresolved_cells and not args.allow_unresolved:
        print("Refusing execution: unresolved configuration fields remain.", file=sys.stderr)
        return 2
    if unresolved_cells:
        print("Refusing execution even with --allow-unresolved; that flag is materialization-only.", file=sys.stderr)
        return 2
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    execution_rows = []
    for record in schedule:
        log_path = logs_dir / f"{record['cell_id']}.log"
        print(f"[{record['index']}/{len(schedule)}] {record['cell_id']}")
        with log_path.open("w", encoding="utf-8") as stream:
            completed = subprocess.run(record["command"], cwd=REPO_ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False, text=True)
        execution_rows.append({
            "cell_id": record["cell_id"],
            "returncode": completed.returncode,
            "log": log_path.relative_to(REPO_ROOT).as_posix(),
            "status": "ok" if completed.returncode == 0 else "failed",
        })
    schedule_payload["execution"]["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    schedule_payload["execution"]["rows"] = execution_rows
    write_json(schedule_path, schedule_payload)
    return 0 if all(row["status"] == "ok" for row in execution_rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
