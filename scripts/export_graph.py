#!/usr/bin/env python3
"""Export a frozen FairU-GSL graph for transfer experiments.

The transfer protocol in ``protocol/table4_manifest.json`` needs the graph
produced after the backbone stage and after FairU refinement has been frozen.
This command reconstructs that boundary from a resolved JSON configuration and
an ordinary PyTorch checkpoint, evaluates the model once in deterministic
``eval`` mode, and writes a portable NumPy archive.

The archive stores the *raw* refined structure ``Ahat_fair``.  It deliberately
does not add a self-loop or apply ``N(B)``: downstream predictors that follow
the manuscript must call ``N(B)=D^-1/2(B+I)D^-1/2`` exactly once.  A separate
manifest records source, dataset, configuration, checkpoint, entropy, and
anchor-index hashes.

Examples (from the repository root)::

    python -B scripts/export_graph.py \
        --config configs/resolved/grcn_baila.json \
        --checkpoint checkpoints/grcn_baila_seed42.pt \
        --entropy entropy/bailA_..._entropy.pt \
        --output transfer/bailA_fairu.npz \
        --representation sparse

For PROSE and scalable IDGL, pass the exact anchor index artifact used by the
run::

    python -B scripts/export_graph.py ... --anchor-indices anchors.npy \
        --representation dense

Their native rectangular operator R induces the exact square backbone message
operator ``row_normalized(R) @ column_normalized(R).T``.  Strict exports apply
FairU to that square structure before export; a rectangular anchor payload is
an explicitly non-strict representation and is never labelled as the paper's
Ahat_fair.  ``--allow-derived-anchors`` is forbidden in strict mode because a
seed-derived permutation is not proof of the historical anchor provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


PAPER_DATASET_ALIASES = {
    "nba": "nba",
    "baila": "bailA",
    "credita": "creditA",
    "germana": "germanA",
    "pokec_n": "pokec_n",
    "pokecn": "pokec_n",
    "pokec_z": "pokec_z",
    "pokecz": "pokec_z",
    "syn1": "syn1",
    "syn2": "syn2",
}
BACKBONES = {"GRCN", "PROGNN", "PROSE", "IDGL", "SLAPS", "SUBLIME"}


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, default=str).encode("utf-8")


def _manifest_digest(entries: Mapping[str, str]) -> str:
    return _sha256_bytes(_canonical_json(dict(entries)))


def _file_manifest(root: Path, files: list[Path]) -> dict[str, Any]:
    entries: dict[str, str] = {}
    root = root.resolve()
    for path in sorted({item.resolve() for item in files}):
        if not path.is_file():
            continue
        try:
            name = path.relative_to(root).as_posix()
        except ValueError:
            # A caller may supply an external checkpoint.  Never write its
            # machine-local absolute path into the public manifest.
            name = path.name
        entries[name] = _sha256_file(path)
    return {
        "sha256": _manifest_digest(entries),
        "file_count": len(entries),
        "files": entries,
    }


def _source_manifest() -> dict[str, Any]:
    """Hash all Python source and install specifications affecting a run."""
    files = [REPO_ROOT / "train.py"]
    for name in ("requirements.txt", "requirements-lock.txt", "environment.yml"):
        candidate = REPO_ROOT / name
        if candidate.is_file():
            files.append(candidate)
    for directory in ("src", "models", "scripts"):
        files.extend((REPO_ROOT / directory).rglob("*.py"))
    return _file_manifest(REPO_ROOT, files)


def _dataset_manifest(dataset_root: Path) -> dict[str, Any]:
    files = [path for path in dataset_root.rglob("*")
             if path.is_file() and not path.is_symlink()]
    if not files:
        raise FileNotFoundError(f"dataset directory contains no files: {dataset_root}")
    return _file_manifest(dataset_root, files)


def _resolve_path(raw: str | os.PathLike[str], *, config_dir: Path | None = None,
                  must_exist: bool = False) -> Path:
    """Resolve a user path without embedding it in output metadata."""
    candidate = Path(raw)
    if candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        options = []
        if config_dir is not None:
            options.append((config_dir / candidate).resolve())
        options.append((REPO_ROOT / candidate).resolve())
        resolved = next((item for item in options if item.exists()), options[0])
    if must_exist and not resolved.is_file():
        raise FileNotFoundError(f"file not found: {resolved}")
    return resolved


def _public_path_hint(raw: str | os.PathLike[str] | None) -> str | None:
    """Return a machine-independent path hint for export metadata.

    Absolute data roots are useful to the local invocation but are not part of
    a reproducible artifact and can reveal a submitter's username or drive
    layout.  Keep repository-relative paths as-is; reduce external paths to a
    single directory name.  The resolved dataset manifest remains the
    authoritative identity check.
    """
    if raw is None:
        return None
    value = Path(raw)
    if not value.is_absolute():
        return value.as_posix()
    return value.name or value.anchor


def _load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read JSON configuration {path}: {error}") from error
    if not isinstance(value, dict):
        raise ValueError(f"configuration {path} must contain a JSON object")
    return value


def _normalise_dataset(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("configuration must provide a dataset name")
    raw = value.strip()
    return PAPER_DATASET_ALIASES.get(raw.lower(), raw)


def _validate_paper_config(config: Mapping[str, Any], *, allow_nonstrict: bool) -> tuple[str, str]:
    backbone = str(config.get("backbone", "GRCN")).upper()
    if backbone not in BACKBONES:
        raise ValueError(f"unsupported backbone {backbone!r}; choose one of {sorted(BACKBONES)}")
    strict = config.get("paper_strict") is True
    if not strict and not allow_nonstrict:
        raise ValueError(
            "graph export requires paper_strict=true; pass --allow-nonstrict "
            "only for an explicitly labelled compatibility export"
        )
    if strict:
        if config.get("freeze_backbone") is not True:
            raise ValueError("paper_strict=true requires freeze_backbone=true")
        epochs = config.get("backbone_pretrain_epochs")
        if isinstance(epochs, bool) or not isinstance(epochs, int) or epochs < 1:
            raise ValueError("paper_strict=true requires backbone_pretrain_epochs >= 1")
        for key, expected in (("tau", 2.0), ("beta", 0.1)):
            value = config.get(key, expected)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or abs(float(value) - expected) > 1e-12:
                raise ValueError(f"paper-strict {key} must equal {expected:g}")
        # ``ungsl_control`` and the explicit no-offset ablation intentionally
        # remove the cross-group offset.  Other strict exports retain 0.2.
        variant = str(config.get("paper_variant", "main")).strip().lower()
        if variant in {"ungsl_control", "control", "ungsl", "ablation_wo_offset", "wo_offset"}:
            expected_delta = 0.0
        elif variant.startswith("ablation_offset"):
            expected_delta = None
        else:
            expected_delta = 0.2
        if expected_delta is not None:
            value = config.get("delta_eps", expected_delta)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or abs(float(value) - expected_delta) > 1e-12:
                raise ValueError(
                    f"strict variant {variant!r} requires delta_eps={expected_delta:g}"
                )
        use_sfs = config.get("use_sfs", config.get("use_fairdrop", True))
        use_phi = config.get("use_phi", True)
        if variant not in {"ungsl_control", "control", "ungsl", "ablation_wo_sfs", "wo_sfs"} \
                and use_sfs is not True:
            raise ValueError("main strict graph export requires use_sfs=true")
        if variant not in {"ungsl_control", "control", "ungsl", "ablation_wo_phi", "wo_phi"} \
                and use_phi is not True:
            raise ValueError("main strict graph export requires use_phi=true")
        if config.get("fair_mode", "default") != "default":
            raise ValueError("strict graph export requires fair_mode='default'")
        if int(config.get("entropy_runs", 3)) != 3:
            raise ValueError("paper-strict graph export requires entropy_runs=3")
    variant = str(config.get("paper_variant", "main" if strict else "unspecified"))
    return backbone, variant


def _torch_load(path: Path, *, device: str):
    import torch

    # Checkpoints contain tensors and primitive provenance only.  Disable
    # arbitrary pickle-object loading explicitly; this is supported by the
    # locked torch==2.1.2 runtime and by newer PyTorch versions.
    return torch.load(path, map_location=device, weights_only=True)


def _is_tensor(value: Any) -> bool:
    try:
        import torch
        return torch.is_tensor(value)
    except ImportError:
        return False


def _extract_state_dict(payload: Any, *, run_index: int) -> dict[str, Any]:
    """Accept common checkpoint wrappers but reject ambiguous payloads."""
    if isinstance(payload, Mapping):
        for key in ("state_dict", "model_state_dict", "weights"):
            candidate = payload.get(key)
            if isinstance(candidate, Mapping):
                return dict(candidate)
        runs = payload.get("runs")
        if isinstance(runs, list) and runs:
            if run_index < 0 or run_index >= len(runs):
                raise ValueError(f"--run-index {run_index} is outside checkpoint runs [0, {len(runs)})")
            run = runs[run_index]
            if isinstance(run, Mapping):
                for key in ("state_dict", "model_state_dict", "weights"):
                    candidate = run.get(key)
                    if isinstance(candidate, Mapping):
                        return dict(candidate)
        # A bare state dict is a mapping whose values are tensors.  Ignore
        # scalar metadata entries so a malformed mixed payload is rejected.
        if payload and all(isinstance(key, str) and _is_tensor(value)
                           for key, value in payload.items()):
            return dict(payload)
    raise ValueError(
        "checkpoint does not contain a model state_dict; save the selected "
        "model weights with torch.save(model.state_dict(), path)"
    )


def _extract_entropy(payload: Any, state_dict: Mapping[str, Any] | None, *, n_nodes: int, device: str):
    import torch

    if _is_tensor(payload):
        value = payload
    elif isinstance(payload, Mapping):
        value = payload.get("entropy")
        if value is None:
            value = payload.get("entropy_vector")
    else:
        value = None
    if value is None and state_dict is not None:
        # FairU's buffer is named fair_ungsl.entropy for square and anchor
        # adapters.  The confidence buffer is accepted as a lossless fallback.
        candidates = [key for key in state_dict if str(key).endswith(".entropy")]
        if candidates:
            value = state_dict[candidates[0]]
        else:
            candidates = [key for key in state_dict
                          if str(key).endswith(".confidence_vector")]
            if candidates:
                confidence = torch.as_tensor(state_dict[candidates[0]], device=device)
                value = -torch.log(confidence.clamp_min(torch.finfo(confidence.dtype).tiny))
    if value is None:
        return None
    value = torch.as_tensor(value, device=device, dtype=torch.float32).reshape(-1)
    if value.numel() != n_nodes:
        raise ValueError(f"entropy vector has {value.numel()} entries; expected {n_nodes}")
    if not bool(torch.isfinite(value).all()) or bool((value < 0).any()):
        raise ValueError("entropy vector must be finite and non-negative")
    return value


def _load_anchor_indices_from_value(value: Any, *, n_nodes: int,
                                    expected: int) -> np.ndarray:
    """Validate an in-memory anchor vector against the graph dimensions."""
    # ``source-graph`` checkpoints may carry the IDs as a CUDA tensor.  Move
    # it explicitly before handing the value to NumPy so validation is
    # independent of the export device.
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        value = value.detach().cpu().numpy()
    result = np.asarray(value)
    if result.ndim != 1 or result.dtype.kind not in "iu":
        raise ValueError("anchor indices must be a one-dimensional integer array")
    result = np.asarray(result, dtype=np.int64)
    if result.size != expected:
        raise ValueError(
            f"anchor index count {result.size} does not match configured R={expected}"
        )
    if result.size and ((result < 0).any() or (result >= n_nodes).any()):
        raise ValueError("anchor index is outside [0, n_nodes)")
    if np.unique(result).size != result.size:
        raise ValueError("anchor indices contain duplicates")
    return result


def _load_anchor_indices(path: Path, *, n_nodes: int, expected: int) -> np.ndarray:
    if path.suffix.lower() == ".npz":
        archive = np.load(path, allow_pickle=False)
        try:
            for key in ("anchor_nodes", "anchor_indices", "indices"):
                if key in archive.files:
                    value = archive[key]
                    break
            else:
                raise ValueError(
                    f"anchor archive {path} lacks anchor_nodes/anchor_indices/indices"
                )
        finally:
            archive.close()
    else:
        value = np.load(path, allow_pickle=False)
    return _load_anchor_indices_from_value(
        value, n_nodes=n_nodes, expected=expected
    )


def _anchor_indices_from_state(state_dict: Mapping[str, Any] | None, *,
                               n_nodes: int, expected: int) -> np.ndarray | None:
    """Read the persistent anchor buffer added by current PROSE/IDGL adapters."""
    if not state_dict:
        return None
    candidates = [
        key for key in state_dict
        if str(key).endswith("_anchor_nodes_idx_state")
        or str(key).endswith("_fixed_anchor_idx_state")
    ]
    for key in candidates:
        value = np.asarray(state_dict[key].detach().cpu().numpy()
                           if hasattr(state_dict[key], "detach")
                           else state_dict[key])
        if value.ndim != 1 or value.size != expected:
            continue
        if value.dtype.kind not in "iu":
            continue
        value = np.asarray(value, dtype=np.int64)
        if value.size == 0 or (value >= 0).all():
            if value.size and ((value < 0).any() or (value >= n_nodes).any()):
                continue
            if np.unique(value).size != value.size:
                continue
            return value
    return None


def _derive_anchor_indices(*, n_nodes: int, expected: int, seed: int) -> np.ndarray:
    # This mirrors the wrappers' torch.randperm call after seeding.  The
    # manifest labels it as derived because any earlier RNG consumption in the
    # historical run would produce a different permutation.
    rng = np.random.default_rng(seed)
    return np.asarray(rng.permutation(n_nodes)[:expected], dtype=np.int64)


def _anchor_digest(anchor_nodes: np.ndarray) -> str:
    """Hash anchor IDs with the same dtype/shape convention as tensor hashes."""
    array = np.ascontiguousarray(np.asarray(anchor_nodes, dtype=np.int64))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(_canonical_json(list(array.shape)))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _load_data(dataset: str, data_root: Path, *, device: str):
    import torch
    from fairness_utils import (feature_norm, load_dataset, remove_self_loops,
                                sparse_mx_to_torch_sparse_tensor)

    loaded = load_dataset(dataset, str(data_root))
    if len(loaded) != 7:
        raise ValueError("load_dataset returned an unexpected tuple")
    adj_sp, features, labels, idx_train, idx_val, idx_test, sensitive = loaded
    del idx_train, idx_val, idx_test
    features = feature_norm(features).to(device)
    observed = remove_self_loops(adj_sp)
    adj = sparse_mx_to_torch_sparse_tensor(observed).to(device).coalesce()
    labels = labels.to(device)
    sensitive = sensitive.to(device)
    return adj, features, labels, sensitive


def _build_model(backbone: str, *, n_nodes: int, n_feat: int, n_class: int,
                 entropy, sensitive, config: Mapping[str, Any], device: str):
    """Use the same six dispatch targets as train.py, without importing CLI."""
    conf = dict(config)
    # Caches are materialized explicitly below.  Constructing with
    # freeze_backbone=true would otherwise make a first forward unexpectedly
    # overwrite a loaded free adjacency in PROGNN.
    conf["freeze_backbone"] = False
    if backbone == "GRCN":
        from models.GRCN.fair_grcn import FairGRCN
        klass = FairGRCN
    elif backbone == "PROGNN":
        from models.PROGNN.fair_prognn import FairPROGNN
        klass = FairPROGNN
    elif backbone == "PROSE":
        from models.PROSE.fair_prose import FairPROSE
        klass = FairPROSE
    elif backbone == "IDGL":
        from models.IDGL.fair_idgl import FairIDGL
        klass = FairIDGL
    elif backbone == "SLAPS":
        from models.SLAPS.fair_slaps import FairSLAPS
        klass = FairSLAPS
    elif backbone == "SUBLIME":
        from models.SUBLIME.fair_sublime import FairSUBLIME
        klass = FairSUBLIME
    else:  # guarded by _validate_paper_config
        raise ValueError(f"unsupported backbone {backbone}")
    return klass(n_nodes=n_nodes, n_feat=n_feat, n_class=n_class,
                 entropy=entropy, sensitive=sensitive, conf=conf,
                 device=device).to(device)


def _set_stage(model, stage: str) -> None:
    setter = getattr(model, "set_stage", None)
    if setter is None:
        model._fairu_enabled = stage == "fairu"
        model._stage = stage
    else:
        setter(stage)


def _state_keys(model, state_dict: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    # Strip DataParallel's conventional prefix if every key has it.
    keys = list(state_dict)
    if keys and all(key.startswith("module.") for key in keys):
        return [key[7:] for key in keys], keys
    return keys, keys


def _load_model_state(model, state_dict: Mapping[str, Any], *, allow_partial: bool) -> dict[str, Any]:
    if state_dict and all(str(key).startswith("module.") for key in state_dict):
        state_dict = {str(key)[7:]: value for key, value in state_dict.items()}
    missing, unexpected = model.load_state_dict(dict(state_dict), strict=False)
    # None-valued lazy buffers and run-time caches are expected to be absent.
    allowed_missing = {
        key for key in missing
        if any(token in key for token in (
            "_anchor_adj", "_adj_norm_cache", "_anchor_nodes_idx_state",
            "_fixed_anchor_idx_state",
        ))
    }
    required_missing = sorted(set(missing) - allowed_missing)
    if required_missing and not allow_partial:
        raise ValueError(
            "checkpoint is missing model state entries: "
            + ", ".join(required_missing[:20])
            + (" ..." if len(required_missing) > 20 else "")
            + "; pass --allow-partial-checkpoint only for a reviewed export"
        )
    return {
        "missing_keys": sorted(missing),
        "unexpected_keys": sorted(unexpected),
        "partial_allowed": bool(allow_partial),
    }


def _tensor_shape(value: Any) -> tuple[int, ...]:
    if isinstance(value, tuple) and len(value) == 3:
        return tuple(int(item) for item in value[2])
    return tuple(int(item) for item in value.shape)


def _validate_graph_values(value: Any) -> None:
    """Enforce the manuscript's non-negative, finite structure contract."""
    import torch
    if isinstance(value, tuple):
        if len(value) != 3:
            raise ValueError("COO graph tuple must be (indices, values, shape)")
        values = value[1]
    elif torch.is_tensor(value):
        values = value.coalesce().values() if value.is_sparse else value
    else:
        raise TypeError("graph must be a torch tensor or COO tuple")
    values = torch.as_tensor(values)
    if not values.is_floating_point():
        values = values.float()
    if values.numel() and not bool(torch.isfinite(values).all()):
        raise ValueError("refined graph contains non-finite values")
    if values.numel() and bool((values < 0).any()):
        raise ValueError("refined graph contains negative values")


def _as_sparse_components(value: Any):
    """Return COO ``(row, col, weight, shape)`` from dense/sparse/tuple input."""
    import torch
    if isinstance(value, tuple):
        if len(value) != 3:
            raise ValueError("COO graph tuple must be (indices, values, shape)")
        indices, vals, shape = value
        indices = torch.as_tensor(indices).detach().cpu().long()
        vals = torch.as_tensor(vals).detach().cpu()
        shape = tuple(int(item) for item in shape)
        if indices.ndim != 2 or indices.shape[0] != 2 or vals.ndim != 1 \
                or vals.numel() != indices.shape[1]:
            raise ValueError("invalid COO graph tuple")
        return (indices[0].numpy(), indices[1].numpy(),
                vals.numpy(), shape)
    if not torch.is_tensor(value):
        raise TypeError("graph must be a torch tensor or COO tuple")
    if value.is_sparse:
        coalesced = value.coalesce().detach().cpu()
        indices = coalesced.indices()
        vals = coalesced.values()
        return (indices[0].numpy(), indices[1].numpy(), vals.numpy(),
                tuple(int(item) for item in coalesced.shape))
    if value.ndim != 2:
        raise ValueError("dense graph must have rank 2")
    value = value.detach().cpu()
    indices = torch.nonzero(value, as_tuple=False).t().contiguous()
    vals = value[indices[0], indices[1]] if indices.numel() else value.new_empty((0,))
    return (indices[0].numpy(), indices[1].numpy(), vals.numpy(),
            tuple(int(item) for item in value.shape))


def _anchor_to_dense(anchor):
    import torch
    if not torch.is_tensor(anchor) or anchor.ndim != 2:
        raise ValueError("anchor structure must be a dense [N,R] tensor")
    row_den = anchor.sum(dim=1, keepdim=True).clamp_min(1e-12)
    col_den = anchor.sum(dim=0, keepdim=True).clamp_min(1e-12)
    row_norm = anchor / row_den
    col_norm = anchor / col_den
    return row_norm @ col_norm.transpose(0, 1)


def _native_anchor(model, refined):
    import torch
    # A square refined return is already the post-FairU paper structure.  Never
    # replace it with the separately cached raw backbone anchor matrix.
    if torch.is_tensor(refined) and refined.ndim == 2 \
            and refined.shape[0] == refined.shape[1]:
        return None
    candidate = getattr(model, "_last_node_anchor_adj", None)
    if candidate is not None:
        return candidate
    if torch.is_tensor(refined) and refined.ndim == 2 \
            and refined.shape[1] != refined.shape[0]:
        return refined
    # IDGL stores the final scalable structure here and returns it as well.
    candidate = getattr(model, "_last_backbone_structure", None)
    if torch.is_tensor(candidate) and candidate.ndim == 2 \
            and candidate.shape[1] != candidate.shape[0]:
        return refined if torch.is_tensor(refined) else candidate
    return None


def _tensor_digest(value: Any) -> str:
    import torch
    if torch.is_tensor(value):
        if value.is_sparse:
            value = value.coalesce()
            payload = {
                "dtype": str(value.dtype),
                "shape": list(value.shape),
                "indices": value.indices().detach().cpu().numpy().tolist(),
                "values": value.values().detach().cpu().numpy().tolist(),
            }
            return _sha256_bytes(_canonical_json(payload))
        array = np.ascontiguousarray(value.detach().cpu().numpy())
    else:
        array = np.ascontiguousarray(np.asarray(value))
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(_canonical_json(list(array.shape)))
    digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def _load_graph_input(path: Path, *, device: str):
    """Optional direct graph input for reviewers who already have Ahat_fair.

    The third return value is an anchor-ID hint when the archive carries one
    (as exports produced by this script do).  It is still validated against the
    selected dataset and can be overridden with ``--anchor-indices``.
    """
    import torch
    suffix = path.suffix.lower()
    if suffix in {".pt", ".pth", ".ckpt"}:
        payload = _torch_load(path, device=device)
        if isinstance(payload, Mapping):
            anchor_hint = None
            # Do not treat a generic COO ``indices`` field as anchor IDs: in a
            # graph checkpoint it normally has shape [2, E] and is ambiguous.
            for anchor_key in ("anchor_nodes", "anchor_indices"):
                if anchor_key in payload:
                    anchor_hint = payload[anchor_key]
                    break
            for key in ("adj", "graph", "refined", "adj_fair", "Ahat_fair"):
                if key in payload:
                    value = payload[key]
                    return (value.to(device) if torch.is_tensor(value)
                            else torch.as_tensor(value, device=device)), payload, anchor_hint
        if torch.is_tensor(payload):
            return payload, None, None
        return torch.as_tensor(payload, device=device), None, None
    if suffix == ".npy":
        return torch.as_tensor(np.load(path, allow_pickle=False), device=device), None, None
    if suffix == ".npz":
        archive = np.load(path, allow_pickle=False)
        try:
            anchor_hint = archive["anchor_nodes"] if "anchor_nodes" in archive.files else None
            if "adj" in archive.files:
                value = torch.as_tensor(archive["adj"], device=device)
            elif {"row", "col", "weight", "shape"}.issubset(archive.files):
                shape = tuple(int(item) for item in archive["shape"].tolist())
                indices = torch.as_tensor(np.vstack((archive["row"], archive["col"])),
                                           device=device, dtype=torch.long)
                values = torch.as_tensor(archive["weight"], device=device)
                value = torch.sparse_coo_tensor(indices, values, shape).coalesce()
            elif "anchor" in archive.files:
                value = torch.as_tensor(archive["anchor"], device=device)
            else:
                raise ValueError(f"graph archive {path} has no supported graph keys")
            return value, None, anchor_hint
        finally:
            archive.close()
    raise ValueError("--source-graph must be .pt/.pth/.ckpt/.npy/.npz")


def _write_archive(output: Path, *, representation: str, graph: Any,
                   anchor_nodes: np.ndarray | None, metadata: dict[str, Any],
                   force: bool, max_dense_elements: int) -> None:
    import torch
    if output.exists() and not force:
        raise FileExistsError(f"refusing to overwrite {output}; pass --force")
    output.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "schema_version": np.asarray(1, dtype=np.int64),
        "artifact_type": np.asarray("frozen_refined_graph"),
        "representation": np.asarray(representation),
        "metadata_json": np.asarray(json.dumps(metadata, sort_keys=True,
                                                ensure_ascii=True)),
    }
    if representation == "dense":
        if not torch.is_tensor(graph):
            raise TypeError("dense graph must be a tensor")
        if graph.is_sparse:
            n_elements = int(np.prod(tuple(int(item) for item in graph.shape)))
            if n_elements > max_dense_elements:
                raise ValueError(
                    f"dense export would allocate {n_elements} elements; "
                    f"increase --max-dense-elements explicitly"
                )
            graph = graph.to_dense()
        array = np.asarray(graph.detach().cpu().numpy())
        if array.ndim != 2 or array.shape[0] != array.shape[1]:
            raise ValueError("dense export requires a square graph")
        payload["adj"] = array
    elif representation == "sparse":
        row, col, weight, shape = _as_sparse_components(graph)
        payload.update({
            "row": np.asarray(row, dtype=np.int64),
            "col": np.asarray(col, dtype=np.int64),
            "weight": np.asarray(weight),
            "shape": np.asarray(shape, dtype=np.int64),
        })
    elif representation == "anchor":
        if not torch.is_tensor(graph) or graph.ndim != 2:
            raise ValueError("anchor export requires a dense [N,R] tensor")
        array = np.asarray(graph.detach().cpu().numpy())
        if anchor_nodes is None or array.shape[1] != anchor_nodes.size:
            raise ValueError("anchor export requires one global node id per column")
        payload.update({
            "anchor": array,
            "anchor_nodes": np.asarray(anchor_nodes, dtype=np.int64),
            "shape": np.asarray(array.shape, dtype=np.int64),
        })
    else:
        raise ValueError(f"unsupported output representation {representation!r}")
    np.savez_compressed(output, **payload)


def _sidecars(output: Path, metadata: dict[str, Any], *, force: bool) -> tuple[Path, Path]:
    manifest_path = output.with_name(output.stem + ".manifest.json")
    checksum_path = output.with_suffix(output.suffix + ".sha256")
    for path in (manifest_path, checksum_path):
        if path.exists() and not force:
            raise FileExistsError(f"refusing to overwrite {path}; pass --force")
    metadata = dict(metadata)
    metadata["output_sha256"] = _sha256_file(output)
    metadata["output_size_bytes"] = output.stat().st_size
    manifest_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    checksum_path.write_text(
        f"{metadata['output_sha256']}  {output.name}\n", encoding="ascii"
    )
    return manifest_path, checksum_path


def export_graph(args: argparse.Namespace) -> dict[str, Any]:
    config_path = _resolve_path(args.config, must_exist=True)
    config = _load_json(config_path)
    if args.backbone:
        config["backbone"] = args.backbone
    if args.dataset:
        config["dataset"] = args.dataset
    backbone, variant = _validate_paper_config(
        config, allow_nonstrict=args.allow_nonstrict
    )
    dataset = _normalise_dataset(config.get("dataset"))
    if config.get("paper_strict") is True:
        if args.allow_derived_anchors:
            raise ValueError(
                "strict export forbids --allow-derived-anchors: seed-derived "
                "indices are not exact historical anchor provenance"
            )
        if args.representation == "anchor":
            raise ValueError(
                "strict export requires dense or sparse post-FairU Ahat_fair, "
                "not a rectangular anchor payload"
            )
    data_root = _resolve_path(
        args.data_root or config.get("data_root", "dataset"),
        config_dir=config_path.parent,
    )
    dataset_root = (data_root / dataset).resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f"dataset directory not found: {dataset_root}")
    output = Path(args.output).resolve()
    if output.suffix.lower() != ".npz":
        raise ValueError("--output must use the .npz suffix")

    source_manifest = _source_manifest()
    data_manifest = _dataset_manifest(dataset_root)
    config_sha256 = _sha256_file(config_path)
    effective_config_sha256 = _sha256_bytes(_canonical_json(config))
    checkpoint_path = None
    checkpoint_sha256 = None
    state_dict = None
    checkpoint_payload = None

    # A direct graph input is useful when a training job intentionally wrote
    # only Ahat_fair.  The normal path remains checkpoint + model reconstruction.
    source_graph = args.source_graph
    if source_graph:
        source_graph_path = _resolve_path(source_graph, config_dir=config_path.parent,
                                          must_exist=True)
        refined, checkpoint_payload, source_anchor_hint = _load_graph_input(
            source_graph_path, device=args.device
        )
        # Even in direct-input mode, validate the graph's row count against the
        # selected dataset so a graph from another preprocessing run cannot be
        # silently attached to this config.
        _adj_data, _features_data, _labels_data, _sensitive_data = _load_data(
            dataset, data_root, device=args.device
        )
        expected_data_nodes = int(_features_data.shape[0])
        checkpoint_sha256 = _sha256_file(source_graph_path)
        checkpoint_path = source_graph_path
        entropy = None
        model_load_info = {"source_graph": True}
        native_anchor = refined if getattr(refined, "ndim", 0) == 2 \
            and int(refined.shape[1]) != int(refined.shape[0]) else None
        anchor_nodes = None
    else:
        raw_checkpoint = args.checkpoint or config.get("checkpoint") \
            or config.get("checkpoint_path") or config.get("model_checkpoint")
        if not raw_checkpoint:
            raise ValueError(
                "a checkpoint is required; pass --checkpoint or set checkpoint "
                "in the resolved config (or use --source-graph)"
            )
        checkpoint_path = _resolve_path(raw_checkpoint, config_dir=config_path.parent,
                                        must_exist=True)
        checkpoint_sha256 = _sha256_file(checkpoint_path)
        checkpoint_payload = _torch_load(checkpoint_path, device=args.device)
        state_dict = _extract_state_dict(checkpoint_payload,
                                         run_index=args.run_index)
        # Load dataset before model construction so entropy dimensions and the
        # classifier's input/output sizes are validated against actual bytes.
        adj, features, labels, sensitive = _load_data(
            dataset, data_root, device=args.device
        )
        n_nodes = int(features.shape[0])
        n_feat = int(features.shape[1])
        n_class = int(labels.max().item()) + 1
        entropy = None
        entropy_path = None
        raw_entropy = args.entropy or config.get("entropy_path")
        if raw_entropy:
            entropy_path = _resolve_path(raw_entropy, config_dir=config_path.parent,
                                         must_exist=True)
            entropy_payload = _torch_load(entropy_path, device=args.device)
            entropy = _extract_entropy(entropy_payload, None, n_nodes=n_nodes,
                                       device=args.device)
        else:
            entropy = _extract_entropy(checkpoint_payload, state_dict,
                                       n_nodes=n_nodes, device=args.device)
        if entropy is None:
            raise ValueError(
                "entropy is unavailable; pass --entropy or save the FairU "
                "entropy buffer in the checkpoint"
            )
        model = _build_model(
            backbone, n_nodes=n_nodes, n_feat=n_feat, n_class=n_class,
            entropy=entropy, sensitive=sensitive, config=config,
            device=args.device,
        )
        model_load_info = _load_model_state(
            model, state_dict, allow_partial=args.allow_partial_checkpoint
        )
        # PROGNN's FGP initializer runs when this cache is absent and would
        # overwrite a loaded free adjacency.  Seed the cache with the observed
        # graph before any forward call.
        if backbone == "PROGNN":
            model._adj_orig_dense = adj.to_dense().detach()
            model._features_cache = features.detach()

        anchor_nodes = None
        anchor_count = None
        is_idgl_scalable = backbone == "IDGL" and bool(
            config.get("scalable_run", n_nodes > 3000)
        )
        is_anchor = backbone == "PROSE" or is_idgl_scalable
        if is_anchor:
            anchor_count = int(config.get(
                "anchor_num" if backbone == "PROSE" else "num_anchors",
                min(700, n_nodes // 2),
            ))
            saved_anchor = _anchor_indices_from_state(
                state_dict, n_nodes=n_nodes, expected=anchor_count
            )
            if saved_anchor is not None and not args.anchor_indices:
                anchor_nodes = saved_anchor
                anchor_source = "checkpoint_state_buffer"
                anchor_hash = _anchor_digest(anchor_nodes)
                anchor_file_hash = None
            elif args.anchor_indices:
                anchor_path = _resolve_path(args.anchor_indices,
                                            config_dir=config_path.parent,
                                            must_exist=True)
                anchor_nodes = _load_anchor_indices(
                    anchor_path, n_nodes=n_nodes, expected=anchor_count
                )
                anchor_source = "explicit_file"
                anchor_hash = _anchor_digest(anchor_nodes)
                anchor_file_hash = _sha256_file(anchor_path)
            elif not args.allow_derived_anchors:
                raise ValueError(
                    f"{backbone} uses a rectangular [N,R] graph; provide the "
                    "exact --anchor-indices artifact (or explicitly pass "
                    "--allow-derived-anchors)"
                )
            else:
                anchor_nodes = _derive_anchor_indices(
                    n_nodes=n_nodes, expected=anchor_count,
                    seed=int(args.seed if args.seed is not None else config.get("seed", 42)),
                )
                anchor_source = "derived_from_seed"
                anchor_hash = _anchor_digest(anchor_nodes)
                anchor_file_hash = None
            if backbone == "PROSE":
                model._anchor_nodes_idx = __import__("torch").as_tensor(
                    anchor_nodes, device=args.device, dtype=__import__("torch").long
                )
            else:
                model._fixed_anchor_idx = __import__("torch").as_tensor(
                    anchor_nodes, device=args.device, dtype=__import__("torch").long
                )
        else:
            anchor_source = None
            anchor_hash = None
            anchor_file_hash = None

        import torch
        torch.manual_seed(int(args.seed if args.seed is not None else config.get("seed", 42)))
        np.random.seed(int(args.seed if args.seed is not None else config.get("seed", 42)))
        model.eval()
        _set_stage(model, "backbone")
        with torch.no_grad():
            model(features, adj)
        if not hasattr(model, "freeze_backbone"):
            raise ValueError(f"{backbone} adapter does not expose freeze_backbone()")
        model.freeze_backbone()
        _set_stage(model, "fairu")
        model.eval()
        with torch.no_grad():
            _, refined, _ = model(features, adj)
        native_anchor = _native_anchor(model, refined)
        if native_anchor is not None and anchor_nodes is None:
            # A caller may use an anchor checkpoint that stores its indices in
            # a model-side attribute; preserve them when available.
            candidate = getattr(model, "_last_anchor_nodes_idx", None)
            if candidate is None:
                candidate = getattr(model, "_fixed_anchor_idx", None)
            if candidate is not None:
                anchor_nodes = np.asarray(candidate.detach().cpu().numpy(), dtype=np.int64)
                anchor_source = "checkpoint_runtime_attribute"
                anchor_hash = _anchor_digest(anchor_nodes)
                anchor_file_hash = None
        entropy_path_hash = (
            _sha256_file(entropy_path) if entropy_path is not None else None
        )

    # Direct graph inputs do not have model/data dimensions yet; infer them.
    if source_graph:
        import torch
        refined = refined
        if not torch.is_tensor(refined):
            raise TypeError("source graph payload must be a torch tensor")
        n_nodes = int(refined.shape[0])
        if n_nodes != expected_data_nodes:
            raise ValueError(
                f"source graph has {n_nodes} nodes but dataset has {expected_data_nodes}"
            )
        if refined.ndim != 2:
            raise ValueError("source graph must have rank 2")
        if refined.shape[1] != n_nodes:
            native_anchor = refined
            anchor_count = int(refined.shape[1])
            if args.anchor_indices:
                anchor_path = _resolve_path(args.anchor_indices,
                                            config_dir=config_path.parent,
                                            must_exist=True)
                anchor_nodes = _load_anchor_indices(
                    anchor_path, n_nodes=n_nodes, expected=anchor_count
                )
                anchor_source = "explicit_file"
                anchor_hash = _anchor_digest(anchor_nodes)
                anchor_file_hash = _sha256_file(anchor_path)
            elif source_anchor_hint is not None:
                anchor_nodes = _load_anchor_indices_from_value(
                    source_anchor_hint, n_nodes=n_nodes, expected=anchor_count
                )
                anchor_source = "source_graph_archive"
                anchor_hash = _anchor_digest(anchor_nodes)
                anchor_file_hash = None
            else:
                raise ValueError("rectangular source graph requires --anchor-indices")
        else:
            native_anchor = None
            anchor_source = None
            anchor_hash = None
            anchor_file_hash = None
        entropy_path_hash = None
        model_load_info = {"source_graph": True}

    if config.get("paper_strict") is True:
        if native_anchor is not None:
            raise ValueError(
                "strict export resolved a rectangular anchor payload instead of "
                "the post-FairU square structure; use --allow-nonstrict only for "
                "an explicitly labelled compatibility export"
            )
    # Select the requested representation. Strict runs reach this point only
    # with a square post-FairU graph. Rectangular anchors are compatibility-only.
    requested = args.representation
    if requested == "auto":
        if native_anchor is not None:
            representation = "anchor"
            graph_for_export = native_anchor
            square_from_rectangular_anchor = False
        elif getattr(refined, "is_sparse", False):
            representation = "sparse"
            graph_for_export = refined
            square_from_rectangular_anchor = False
        else:
            representation = "dense"
            graph_for_export = refined
            square_from_rectangular_anchor = False
    elif requested == "anchor":
        if native_anchor is None:
            raise ValueError("--representation anchor requires a native [N,R] structure")
        representation = "anchor"
        graph_for_export = native_anchor
        square_from_rectangular_anchor = False
    elif requested in {"dense", "sparse"}:
        if native_anchor is not None:
            import torch
            n_square = int(native_anchor.shape[0]) * int(native_anchor.shape[0])
            if n_square > args.max_dense_elements:
                raise ValueError(
                    f"anchor-to-square expansion would allocate {n_square} elements, "
                    f"above --max-dense-elements={args.max_dense_elements}"
                )
            graph_for_export = _anchor_to_dense(native_anchor)
            square_from_rectangular_anchor = True
        else:
            graph_for_export = refined
            square_from_rectangular_anchor = False
        representation = requested
    else:
        raise ValueError("--representation must be auto, dense, sparse, or anchor")

    _validate_graph_values(graph_for_export)
    if representation == "dense" and getattr(graph_for_export, "ndim", 0) == 2:
        elements = int(np.prod(tuple(int(item) for item in graph_for_export.shape)))
        if elements > args.max_dense_elements:
            raise ValueError(
                f"dense export would allocate {elements} elements, above "
                f"--max-dense-elements={args.max_dense_elements}"
            )

    config_snapshot = {
        key: value for key, value in config.items()
        if not str(key).startswith("_")
        and key not in {"checkpoint", "checkpoint_path", "model_checkpoint", "entropy_path"}
    }
    metadata: dict[str, Any] = {
        "schema_version": 1,
        "artifact_type": "frozen_refined_graph",
        "paper": "DASFAA 2027 FairU-GSL",
        "dataset": dataset,
        "backbone": backbone,
        "paper_variant": variant,
        "paper_strict": bool(config.get("paper_strict") is True),
        "representation": representation,
        "payload_semantics": "Ahat_fair, unnormalized refined structure",
        "normalization_contract": "N(B)=D^-1/2(B+I)D^-1/2; consumer adds I exactly once",
        "self_loop_policy": "graph payload does not add a prediction self-loop",
        "shape": list(_tensor_shape(graph_for_export)),
        "dtype": str(getattr(graph_for_export, "dtype", "unknown")),
        "non_strict_square_from_rectangular_anchor": bool(square_from_rectangular_anchor),
        "square_induction_semantics": (
            "exact native induction of a non-strict rectangular payload; "
            "not a strict post-FairU square export"
            if square_from_rectangular_anchor else None
        ),
        "anchor": {
            "is_rectangular": bool(representation == "anchor" or native_anchor is not None),
            "count": int(anchor_nodes.size) if anchor_nodes is not None else None,
            "indices_source": anchor_source,
            "indices_sha256": anchor_hash,
            "indices_artifact_sha256": anchor_file_hash,
            "square_expansion": (
                "exact native induction row_normalized(R) @ column_normalized(R).T "
                "of a non-strict rectangular payload; not a strict post-FairU square export"
                if native_anchor is not None else None
            ),
            "is_paper_square_N": False if native_anchor is not None else None,
        },
        "source": source_manifest,
        "source_sha256": source_manifest["sha256"],
        "dataset_manifest": data_manifest,
        "data_sha256": data_manifest["sha256"],
        "config_sha256": config_sha256,
        "effective_config_sha256": effective_config_sha256,
        "config_path_basename": config_path.name,
        "config_overrides": {
            key: value for key, value in {
                "backbone": args.backbone,
                "dataset": args.dataset,
                # Never persist a caller's absolute filesystem path.  The
                # dataset manifest above is the reproducibility identity; this
                # value is only a human-readable hint for the invocation.
                "data_root": _public_path_hint(args.data_root),
            }.items() if value is not None
        },
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_path_basename": checkpoint_path.name if checkpoint_path else None,
        "entropy_tensor_sha256": _tensor_digest(entropy) if entropy is not None else None,
        "entropy_cache_sha256": entropy_path_hash,
        "model_load": model_load_info,
        "command_contract": {
            "sfs": "disabled by eval() for deterministic export",
            "freeze_boundary": "backbone forward -> freeze_backbone() -> FairU eval forward",
        },
    }
    _write_archive(
        output, representation=representation, graph=graph_for_export,
        anchor_nodes=anchor_nodes, metadata=metadata, force=args.force,
        max_dense_elements=args.max_dense_elements,
    )
    # Add output hash only after the archive bytes are final.
    manifest_path, checksum_path = _sidecars(output, metadata, force=args.force)
    metadata["output_sha256"] = _sha256_file(output)
    metadata["output_manifest"] = manifest_path.name
    metadata["output_checksum"] = checksum_path.name
    # Rewrite the manifest once with its own output references and final hash.
    manifest_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n",
                             encoding="utf-8")
    return {
        "output": str(output),
        "manifest": str(manifest_path),
        "checksum": str(checksum_path),
        "representation": representation,
        "shape": metadata["shape"],
        "output_sha256": metadata["output_sha256"],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path,
                        help="resolved JSON config used for the run")
    parser.add_argument("--checkpoint", type=Path,
                        help="selected model checkpoint (or set config checkpoint)")
    parser.add_argument("--source-graph", type=Path,
                        help="optional precomputed Ahat_fair tensor/archive")
    parser.add_argument("--entropy", type=Path,
                        help="entropy .pt cache; otherwise read checkpoint buffer")
    parser.add_argument("--anchor-indices", type=Path,
                        help="exact global anchor IDs (.npy or .npz)")
    parser.add_argument("--output", required=True, type=Path,
                        help="destination .npz archive")
    parser.add_argument("--representation", choices=("auto", "dense", "sparse", "anchor"),
                        default="auto")
    parser.add_argument("--data-root", "--data_root", dest="data_root", type=Path,
                        help="override config data_root")
    parser.add_argument("--backbone", choices=sorted(BACKBONES),
                        help="override config backbone")
    parser.add_argument("--dataset", help="override config dataset")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int,
                        help="seed used only for derived anchor indices")
    parser.add_argument("--run-index", type=int, default=0,
                        help="state_dict run to select from a checkpoint wrapper")
    parser.add_argument("--max-dense-elements", type=int, default=100_000_000,
                        help="allocation guard for dense/anchor expansion")
    parser.add_argument(
        "--allow-derived-anchors", action="store_true",
        help=(
            "non-strict compatibility only: derive anchor IDs from a seed and "
            "mark them as unverified provenance; forbidden in paper-strict export"
        ),
    )
    parser.add_argument("--allow-partial-checkpoint", action="store_true",
                        help="permit missing state entries after a reviewed checkpoint conversion")
    parser.add_argument("--allow-nonstrict", action="store_true",
                        help="permit legacy compatibility exports; metadata will retain paper_strict=false")
    parser.add_argument("--force", action="store_true",
                        help="allow replacing archive and sidecars")
    args = parser.parse_args(argv)
    if args.max_dense_elements < 1:
        parser.error("--max-dense-elements must be positive")
    if args.source_graph and args.checkpoint:
        parser.error("--source-graph and --checkpoint are mutually exclusive")
    try:
        record = export_graph(args)
    except (FileNotFoundError, FileExistsError, OSError, TypeError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(record, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
