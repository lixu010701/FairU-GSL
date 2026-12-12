"""
FairU-GSL Training Script.

Usage:
    python train.py --config configs/examples/grcn_germanA.json --device cuda:0
    python train.py --dataset syn1 --backbone GRCN --n_epochs 5 --n_runs 1 --device cpu
"""

import os
import sys
import json
import time
import argparse
import ast
import hashlib
import platform
import random
import re
import numpy as np
import torch
import torch.nn.functional as F
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

# Expose src/ on sys.path so that core modules can be imported by name from
# both this file and any sub-module under models/.
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from fairness_utils import (
    load_dataset,
    sparse_mx_to_torch_sparse_tensor,
    remove_self_loops,
    add_self_loops,
    compute_fairness_metrics,
    feature_norm,
)
from fairness_loss import FairnessLoss
from adversarial import SensitiveDiscriminator, compute_adv_loss
from fair_contrastive import FairContrastiveHead
from gcn import GCN, normalize_adj, normalize_adj_sparse
from config_schema import (
    auxiliary_hidden_errors,
    effective_config,
    normalized_paper_variant,
    semantic_config_errors,
)
from split_utils import load_fixed_split, split_index_digest
# normalize_adj imported for contrastive loss path


def _set_model_stage(model, stage):
    """Set the explicit two-stage protocol state on a backbone wrapper.

    Every checked-in wrapper implements ``set_stage``.  The attribute fallback
    keeps the runner usable with a third-party wrapper while still making the
    intended FairU bypass explicit during stage one.
    """
    stage = str(stage).lower()
    if stage not in {"backbone", "fairu"}:
        raise ValueError("model stage must be 'backbone' or 'fairu'")
    setter = getattr(model, "set_stage", None)
    if setter is not None:
        setter(stage)
    else:
        model._fairu_enabled = (stage == "fairu")
        model._stage = stage


def _trainable_parameters(parameters):
    """Return unique parameters that are currently allowed to update."""
    result = []
    seen = set()
    for parameter in parameters:
        if not isinstance(parameter, torch.Tensor) or not parameter.requires_grad:
            continue
        marker = id(parameter)
        if marker in seen:
            continue
        seen.add(marker)
        result.append(parameter)
    return result


# ============================================================
# Entropy Computation (Pre-training step)
# ============================================================

def compute_entropy_standalone(features, adj, labels, train_mask, val_mask,
                                n_feat, n_class, device, n_runs=3,
                                n_epochs=200, lr=0.01, hidden=64, dropout=0.5,
                                class_weights=None, base_seed=42,
                                paper_strict=False):
    """
    Standalone entropy computation.

    Parameters
    ----------
    features, adj, labels : torch.Tensor
        Graph data on device.
    train_mask, val_mask : torch.Tensor
        Boolean masks.
    n_feat, n_class : int
        Feature and class dimensions.
    device : str
        Device.
    n_runs : int
        Number of GCN training runs.
    n_epochs : int
        Epochs per run.
    lr : float
        Learning rate.
    hidden : int
        Hidden dimension.
    dropout : float
        Dropout rate.
    base_seed : int
        First ensemble seed. Subsequent members add 100 to this value.

    Returns
    -------
    torch.Tensor
        Averaged entropy vector [N] on device.
    """
    # In the paper protocol ``adj`` is the loop-free observed A and the
    # normalizer owns the single +I operation.  Legacy runs retain their
    # historical compatibility normalizer and loader boundary.
    n_nodes = adj.shape[0]
    if paper_strict:
        from gcn import normalize_paper_adj, normalize_paper_adj_sparse
        if n_nodes > 5000:
            adj_sp = adj.to_sparse() if not adj.is_sparse else adj
            adj_norm = normalize_paper_adj_sparse(adj_sp)
        else:
            adj_norm = normalize_paper_adj(adj)
    else:
        if n_nodes > 5000:
            adj_sp = adj.to_sparse() if not adj.is_sparse else adj
            adj_norm = normalize_adj_sparse(adj_sp)
        else:
            adj_norm = normalize_adj(adj)
    all_entropies = []

    for run in range(n_runs):
        seed = base_seed + run * 100
        torch.manual_seed(seed)
        np.random.seed(seed)

        model = GCN(n_feat, hidden, n_class, dropout).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

        best_val_loss = float('inf')
        best_state = None

        for epoch in range(n_epochs):
            model.train()
            optimizer.zero_grad()
            output = model(features, adj_norm)
            loss = F.cross_entropy(output[train_mask], labels[train_mask], weight=class_weights)
            loss.backward()
            optimizer.step()

            model.eval()
            with torch.no_grad():
                val_output = model(features, adj_norm)
                val_loss = F.cross_entropy(val_output[val_mask], labels[val_mask], weight=class_weights)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = deepcopy(model.state_dict())

        # Load best model and compute entropy
        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            output = model(features, adj_norm)
            probs = F.softmax(output, dim=1)
            # Shannon entropy: H = -sum(p * log(p))
            log_probs = torch.log(probs + 1e-10)
            entropy = -(probs * log_probs).sum(dim=1)  # [N]

        all_entropies.append(entropy)
        print(f"  Entropy run {run + 1}/{n_runs}: mean={entropy.mean():.4f}, max={entropy.max():.4f}")

    # Average entropies across runs
    avg_entropy = torch.stack(all_entropies).mean(dim=0)
    return avg_entropy


def stable_config_hash(values, length=12):
    """Return a short, deterministic hash for JSON-compatible values."""
    payload = json.dumps(values, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()[:length]


FINAL_MUTABLE_CONFIG_KEYS = {
    'config', 'data_root', 'entropy_dir', 'results_dir', 'run_name',
    'dump_extra_path', 'checkpoint_dir', 'evaluate_test', 'n_runs', 'device',
    'tuning_provenance',
}


def scientific_config_hash(values):
    """Hash model/data-selection settings while allowing final-run controls."""
    values = effective_config(values)
    scientific = {
        key: value
        for key, value in values.items()
        if not key.startswith('_') and key not in FINAL_MUTABLE_CONFIG_KEYS
    }
    return stable_config_hash(scientific, length=64)


def file_sha256(path):
    """Return the SHA-256 digest of one file."""
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def portable_repo_path(path):
    """Return a repository-relative path without leaking workstation paths."""
    candidate = Path(path).resolve()
    repo_root = Path(__file__).resolve().parent
    try:
        return candidate.relative_to(repo_root).as_posix()
    except ValueError:
        # External datasets/splits may be used for local experiments, but an
        # absolute path must never be copied into a public result artifact.
        return "<external>"


def verify_tuning_artifacts(tuning_provenance, repo_root):
    """Verify the immutable validation-selection files named by best_config."""
    required_files = (
        ('search_manifest', 'search_manifest_sha256', 'search manifest'),
        (
            'selected_trial_config',
            'selected_input_config_file_sha256',
            'selected trial config',
        ),
        ('selected_result', 'selected_result_sha256', 'selected trial result'),
        ('trial_events', 'trial_events_sha256', 'trial event ledger'),
        ('leaderboard_json', 'leaderboard_json_sha256', 'JSON leaderboard'),
        ('leaderboard_csv', 'leaderboard_csv_sha256', 'CSV leaderboard'),
    )
    root = Path(repo_root).resolve()
    for path_key, hash_key, label in required_files:
        raw_path = tuning_provenance.get(path_key)
        expected_hash = tuning_provenance.get(hash_key)
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError(f'tuning_provenance.{path_key} must be a relative path')
        candidate = Path(raw_path)
        if candidate.is_absolute():
            raise ValueError(f'tuning_provenance.{path_key} must be repository-relative')
        resolved = (root / candidate).resolve()
        try:
            resolved.relative_to(root)
        except ValueError as error:
            raise ValueError(
                f'tuning_provenance.{path_key} resolves outside the repository'
            ) from error
        if not resolved.is_file():
            raise ValueError(f'{label} is missing: {raw_path}')
        if not isinstance(expected_hash, str) or not re.fullmatch(
            r'[0-9a-f]{64}', expected_hash
        ):
            raise ValueError(f'tuning_provenance.{hash_key} must be a lowercase SHA-256')
        if file_sha256(resolved) != expected_hash:
            raise ValueError(
                f'{label} differs from the validation-selected tuning artifact'
            )


def tensor_sha256(tensor):
    """Hash tensor dtype, shape, and contiguous CPU value bytes."""
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode('ascii'))
    digest.update(json.dumps(list(value.shape), separators=(',', ':')).encode('ascii'))
    digest.update(value.numpy().tobytes(order='C'))
    return digest.hexdigest()


def file_manifest(files, root):
    """Hash files using paths relative to root, never machine-local paths."""
    entries = {
        path.relative_to(root).as_posix(): file_sha256(path)
        for path in sorted(set(files))
    }
    return {
        'sha256': stable_config_hash(entries, length=64),
        'file_count': len(entries),
        'files': entries,
    }


def training_source_manifest():
    """Hash source files that can affect training and artifact execution."""
    repo_root = Path(__file__).resolve().parent
    files = [repo_root / 'train.py']
    # A result is tied to the published dependency contract as well as to the
    # Python sources.  Optional files are included only when present so local
    # development remains supported.
    for name in ('requirements.txt', 'requirements-lock.txt', 'environment.yml'):
        candidate = repo_root / name
        if candidate.is_file():
            files.append(candidate)
    for directory in ('src', 'models', 'scripts'):
        files.extend(sorted((repo_root / directory).rglob('*.py')))
    return file_manifest(files, repo_root)


def dataset_file_manifest(data_root, dataset):
    """Hash the actual files supplied for the selected dataset."""
    root = Path(data_root)
    if not root.is_absolute():
        root = (Path.cwd() / root).resolve()
    dataset_root = (root / dataset).resolve()
    if not dataset_root.is_dir():
        raise FileNotFoundError(f'dataset directory not found: {dataset_root}')
    files = [path for path in dataset_root.rglob('*') if path.is_file()]
    if not files:
        raise FileNotFoundError(f'dataset directory contains no files: {dataset_root}')
    return file_manifest(files, dataset_root)


def consumed_config_keys():
    """Discover literal conf.get keys used by the training implementation."""
    repo_root = Path(__file__).resolve().parent
    files = [repo_root / 'train.py']
    files.extend(sorted((repo_root / 'models').rglob('*.py')))
    files.extend(sorted((repo_root / 'src').rglob('*.py')))
    keys = set()
    for path in files:
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            function = node.func
            if (
                isinstance(function, ast.Attribute)
                and function.attr == 'get'
                and isinstance(function.value, ast.Name)
                and function.value.id == 'conf'
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                keys.add(node.args[0].value)
    return keys


def validate_file_config(parser, file_conf):
    """Reject unknown JSON keys and values that bypass argparse validation."""
    actions = {
        action.dest: action
        for action in parser._actions
        if action.dest not in {'help', argparse.SUPPRESS}
    }
    allowed = set(actions) | consumed_config_keys() | {'tuning_provenance'}
    internal = sorted(key for key in file_conf if key.startswith('_'))
    if internal:
        parser.error(
            'configuration may not set internal key(s): ' + ', '.join(internal)
        )
    unknown = sorted(set(file_conf) - allowed)
    if unknown:
        parser.error(
            'unknown configuration key(s): '
            + ', '.join(unknown)
            + '; fix spelling or register the key in the implementation'
        )

    for key, value in file_conf.items():
        action = actions.get(key)
        if action is None:
            continue
        if isinstance(action, argparse.BooleanOptionalAction):
            if not isinstance(value, bool):
                parser.error(f'configuration key {key!r} must be a JSON boolean')
        elif action.type is int and (not isinstance(value, int) or isinstance(value, bool)):
            parser.error(f'configuration key {key!r} must be an integer')
        elif action.type is float and (
            not isinstance(value, (int, float)) or isinstance(value, bool)
        ):
            parser.error(f'configuration key {key!r} must be a number')
        elif action.type is str and not isinstance(value, str):
            parser.error(f'configuration key {key!r} must be a string')
        if action.choices is not None and value not in action.choices:
            parser.error(
                f'configuration key {key!r} must be one of '
                f'{list(action.choices)!r}; received {value!r}'
            )


def explicit_cli_keys(parser, argv):
    """Return argparse destinations explicitly supplied on the command line."""
    keys = set()
    option_actions = parser._option_string_actions
    for token in argv:
        if not token.startswith('--'):
            continue
        option = token.split('=', 1)[0]
        action = option_actions.get(option)
        if action is not None and action.dest not in {'help', argparse.SUPPRESS}:
            keys.add(action.dest)
    return keys


def state_dict_to_cpu(model):
    """Copy parameters and persistent buffers without retaining GPU storage."""
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def state_dict_sha256(state_dict):
    """Hash a state dict independently of pickle/container metadata."""
    digest = hashlib.sha256()
    for key in sorted(state_dict):
        value = state_dict[key]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f'checkpoint state entry {key!r} is not a tensor')
        if value.is_sparse:
            value = value.coalesce()
            digest.update(key.encode('utf-8'))
            digest.update(str(value.dtype).encode('ascii'))
            digest.update(json.dumps(list(value.shape), separators=(',', ':')).encode('ascii'))
            digest.update(value.indices().detach().cpu().contiguous().numpy().tobytes())
            digest.update(value.values().detach().cpu().contiguous().numpy().tobytes())
        else:
            value = value.detach().cpu().contiguous()
            digest.update(key.encode('utf-8'))
            digest.update(str(value.dtype).encode('ascii'))
            digest.update(json.dumps(list(value.shape), separators=(',', ':')).encode('ascii'))
            digest.update(value.numpy().tobytes(order='C'))
    return digest.hexdigest()


def _portable_named_path(path):
    """Return a result-safe path, retaining only an external basename."""
    candidate = Path(path).resolve()
    repo_root = Path(__file__).resolve().parent
    try:
        return candidate.relative_to(repo_root).as_posix()
    except ValueError:
        return f'<external>/{candidate.name}'


def save_selected_checkpoint(conf, best_state, *, entropy, selection,
                             execution_branch, split_provenance,
                             entropy_record):
    """Persist one selected model state when ``checkpoint_dir`` is enabled.

    Checkpoint output is opt-in because binary model files are intentionally
    outside the anonymous source release.  The payload uses a simple wrapper
    accepted by ``scripts/export_graph.py`` and carries enough provenance to
    bind it to the selected validation epoch without embedding machine paths.
    """
    raw_root = conf.get('checkpoint_dir')
    if raw_root in (None, ''):
        return None
    if not isinstance(raw_root, (str, os.PathLike)):
        raise ValueError('checkpoint_dir must be a path string when supplied')
    root = Path(raw_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    dataset = str(conf.get('dataset', 'dataset'))
    backbone = str(conf.get('backbone', 'GRCN')).upper()
    variant = str(conf.get('paper_variant') or 'unspecified')
    seed = int(conf.get('_run_seed', conf.get('seed', 42)))
    safe = lambda value: re.sub(r'[^A-Za-z0-9_.-]+', '-', str(value)).strip('-') or 'run'
    stem = f'{safe(dataset)}_{safe(backbone)}_{safe(variant)}_seed{seed}'
    checkpoint_path = root / f'{stem}.pt'
    manifest_path = root / f'{stem}.manifest.json'
    checksum_path = root / f'{stem}.pt.sha256'
    existing = [path for path in (checkpoint_path, manifest_path, checksum_path)
                if path.exists()]
    if existing:
        raise FileExistsError(
            'refusing to overwrite checkpoint artifact(s): '
            + ', '.join(str(path) for path in existing)
        )

    state_digest = state_dict_sha256(best_state)
    payload = {
        'schema_version': 1,
        'artifact_type': 'selected_model_checkpoint',
        'state_dict': best_state,
        # Keeping entropy at the top level makes old/custom adapters exportable
        # even when they do not register an entropy buffer in their state dict.
        'entropy': entropy.detach().cpu().clone() if isinstance(entropy, torch.Tensor) else entropy,
        'metadata': {
            'dataset': dataset,
            'backbone': backbone,
            'paper_variant': variant,
            'paper_strict': bool(conf.get('paper_strict', False)),
            'seed': seed,
            'selected_epoch': int(selection.get('selected_epoch', 0)),
            'selection': selection,
            'execution_branch': execution_branch,
            'split_provenance': split_provenance,
            'entropy': entropy_record,
            'state_dict_sha256': state_digest,
        },
    }
    torch.save(payload, checkpoint_path)
    checkpoint_hash = file_sha256(checkpoint_path)
    manifest = {
        'schema_version': 1,
        'artifact_type': 'selected_model_checkpoint_manifest',
        'checkpoint_file': checkpoint_path.name,
        'checkpoint_sha256': checkpoint_hash,
        'checkpoint_size_bytes': checkpoint_path.stat().st_size,
        'state_dict_sha256': state_digest,
        'dataset': dataset,
        'backbone': backbone,
        'paper_variant': variant,
        'paper_strict': bool(conf.get('paper_strict', False)),
        'seed': seed,
        'selected_epoch': int(selection.get('selected_epoch', 0)),
        'selection': selection,
        'execution_branch': execution_branch,
        'split_provenance': split_provenance,
        'entropy': entropy_record,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, default=str) + '\n',
        encoding='utf-8',
    )
    checksum_path.write_text(
        f'{checkpoint_hash}  {checkpoint_path.name}\n', encoding='ascii'
    )
    return {
        'saved': True,
        'path': _portable_named_path(checkpoint_path),
        'manifest': _portable_named_path(manifest_path),
        'checksum': _portable_named_path(checksum_path),
        'sha256': checkpoint_hash,
        'size_bytes': checkpoint_path.stat().st_size,
        'state_dict_sha256': state_digest,
    }


# ============================================================
# Model Selection: Algorithm 1 (Paper 16, KDD 2024)
# ============================================================

def algorithm1_select(epoch_history):
    """Select best epoch using Algorithm 1 from FairGraphBench (KDD 2024).

    Scans every ratio from 0.95 down to 0.90 and retains a candidate only
    when it strictly improves SP+EO while satisfying that ratio's ACC, AUC,
    and F1 constraints. This intentionally does not stop at the first ratio
    with a feasible epoch.

    Parameters
    ----------
    epoch_history : list of dict
        Each dict has keys: epoch, acc, auc, f1, sp, eo, state_dict.

    Returns
    -------
    dict or None
        The selected entry from epoch_history, or None if empty.
    """
    if not epoch_history:
        return None

    max_acc = max(e['acc'] for e in epoch_history)
    max_auc = max(e['auc'] for e in epoch_history)
    max_f1  = max(e['f1']  for e in epoch_history)

    best_fairness = float('inf')
    selected = epoch_history[0].copy()
    selected['algorithm1_selection_update_ratio'] = None
    selected['algorithm1_fallback'] = True
    threshold_ratios = [0.95, 0.94, 0.93, 0.92, 0.91, 0.90]

    for ratio in threshold_ratios:
        thr_acc = max_acc * ratio
        thr_auc = max_auc * ratio
        thr_f1  = max_f1  * ratio
        for entry in epoch_history:
            if (entry['acc'] >= thr_acc and
                    entry['auc'] >= thr_auc and
                    entry['f1'] >= thr_f1):
                fairness = entry['sp'] + entry['eo']
                if fairness < best_fairness:
                    best_fairness = fairness
                    selected = entry.copy()
                    selected['algorithm1_selection_update_ratio'] = ratio
                    selected['algorithm1_fallback'] = False

    return selected


# ============================================================
# Training Loop
# ============================================================

def train_fair_grcn(conf, device='cuda:0'):
    """
    Main training function for a GSL backbone with FairU-GSL refinement.

    Parameters
    ----------
    conf : dict
        Configuration dictionary.
    device : str
        Device to use.
    """
    dataset_name = conf['dataset']
    data_root = conf.get('data_root', 'dataset/')
    # The manuscript's ``A`` is loop-free; ``N(B)`` adds exactly one identity
    # matrix inside the normalization helper.  Keep the old loader output
    # available for legacy runs, but make the strict boundary explicit before
    # entropy estimation or any backbone is constructed.
    strict_two_stage = bool(conf.get('paper_strict', False))

    print(f"=" * 60)
    print(f"FairU-GSL Training: {dataset_name}")
    print(f"=" * 60)

    # --- Load dataset ---
    print(f"\n[1/5] Loading dataset: {dataset_name}")
    adj_sp, features, labels, idx_train, idx_val, idx_test, sensitive = \
        load_dataset(dataset_name, data_root)

    n_nodes = int(features.shape[0])
    split_file_value = conf.get('split_file')
    if split_file_value is not None and (not isinstance(split_file_value, str)
                                         or not split_file_value.strip()):
        raise ValueError('split_file must be a non-empty path string when supplied')

    # The loader's seed-20 split remains a documented fallback, but an
    # archival run can provide the exact exported arrays.  Validate the NPZ,
    # sidecar, dataset manifest, labels, and sensitive vector before any
    # preprocessing or entropy estimation occurs.
    if split_file_value:
        split_path = Path(split_file_value)
        if not split_path.is_absolute():
            split_path = (Path.cwd() / split_path).resolve()
        expected_dataset_hash = (
            conf.get('_dataset_provenance', {}) or {}
        ).get('sha256')
        if expected_dataset_hash is None:
            expected_dataset_hash = dataset_file_manifest(
                data_root, dataset_name
            ).get('sha256')
        labels_for_split = labels.detach().cpu().numpy() \
            if hasattr(labels, 'detach') else np.asarray(labels)
        sensitive_for_split = sensitive.detach().cpu().numpy() \
            if hasattr(sensitive, 'detach') else np.asarray(sensitive)
        try:
            fixed_train, fixed_val, fixed_test, split_meta = load_fixed_split(
                split_path,
                dataset=dataset_name,
                n_nodes=n_nodes,
                labels=labels_for_split,
                sensitive=sensitive_for_split,
                expected_dataset_sha256=expected_dataset_hash,
                require_hash=True,
                require_metadata=True,
            )
        except (FileNotFoundError, OSError, ValueError) as error:
            raise ValueError(f'invalid fixed split artifact: {error}') from error
        idx_train = torch.as_tensor(fixed_train, dtype=torch.long)
        idx_val = torch.as_tensor(fixed_val, dtype=torch.long)
        idx_test = torch.as_tensor(fixed_test, dtype=torch.long)
        sidecar_path = split_meta.get('sidecar')
        split_provenance = {
            'source': 'fixed_split_file',
            'validated': True,
            'path': portable_repo_path(split_path),
            'sidecar': portable_repo_path(sidecar_path)
                if sidecar_path else None,
            'sha256': split_meta.get('sha256'),
            'sidecar_sha256': file_sha256(Path(sidecar_path))
                if sidecar_path else None,
            'dataset_manifest_sha256': split_meta.get(
                'dataset_manifest_sha256'
            ),
            'labels_sha256': split_meta.get('labels_sha256'),
            'sensitive_sha256': split_meta.get('sensitive_sha256'),
            'index_digest': split_meta.get('index_digest'),
            'counts': split_meta.get('counts'),
            'loader_split_seed': split_meta.get('loader_split_seed'),
        }
    else:
        split_provenance = {
            'source': 'loader_reconstructed',
            'validated': False,
            'path': None,
            'sidecar': None,
            'sha256': None,
            'sidecar_sha256': None,
            'dataset_manifest_sha256': (
                conf.get('_dataset_provenance', {}) or {}
            ).get('sha256'),
            'labels_sha256': None,
            'sensitive_sha256': None,
            'index_digest': split_index_digest(
                idx_train, idx_val, idx_test
            ),
            'counts': {
                'train': int(len(idx_train)),
                'validation': int(len(idx_val)),
                'test': int(len(idx_test)),
            },
            'loader_split_seed': 20,
            'warning': (
                'concrete split_indices.npz was not supplied; using the '
                'loader reconstruction with seed 20'
            ),
        }

    # Section 6.10 reduces labels only in group h, where h is selected from the
    # 100%-label reference entropy ensemble.  The actual intervention is applied
    # after feature/graph normalization so the same reference ensemble can be
    # computed or reused before the training mask changes.
    _min_ratio = conf.get('minority_label_ratio', 1.0)
    if isinstance(_min_ratio, bool) or not isinstance(_min_ratio, (int, float)) \
            or not np.isfinite(float(_min_ratio)) or not 0.0 < float(_min_ratio) <= 1.0:
        raise ValueError('minority_label_ratio must be a finite number in (0, 1]')
    _min_ratio = float(_min_ratio)
    _ratio_requested = _min_ratio < 1.0 - 1e-12
    if strict_two_stage and _ratio_requested:
        _ratio_dataset = dataset_name.lower().replace('-', '').replace('_', '')
        if conf.get('backbone', 'GRCN').upper() != 'GRCN' \
                or _ratio_dataset not in {'credita', 'syn2'}:
            raise ValueError(
                'paper Section 6.10 uses GRCN on CreditA and Syn-2 only'
            )
        if not any(abs(_min_ratio - value) <= 1e-12
                   for value in (0.8, 0.6, 0.4, 0.2)):
            raise ValueError(
                'paper Section 6.10 label ratios are 0.8, 0.6, 0.4, and 0.2'
            )
    _pre_ratio_split_digest = split_provenance.get('index_digest')
    _pre_ratio_split_counts = dict(split_provenance.get('counts', {}))
    _label_ratio_record = {
        'requested_ratio': _min_ratio,
        'high_entropy_group_h': None,
        'status': 'reference_100_percent' if not _ratio_requested else 'pending_reference_selection',
    }

    n_feat = features.shape[1]
    n_class = labels.max().item() + 1

    runtime_config_errors = auxiliary_hidden_errors(
        conf.get('backbone', 'GRCN'), conf, n_nodes=n_nodes
    )
    if runtime_config_errors:
        raise ValueError('; '.join(runtime_config_errors))

    print(f"  Nodes: {n_nodes}, Features: {n_feat}, Classes: {n_class}")
    print(f"  Sensitive groups: 0={int((sensitive == 0).sum())}, 1={int((sensitive == 1).sum())}")
    print(f"  Train/Val/Test: {len(idx_train)}/{len(idx_val)}/{len(idx_test)}")

    # Check label distribution
    for c in range(labels.max().item() + 1):
        n_c = (labels == c).sum().item()
        n_train_c = (labels[idx_train] == c).sum().item()
        print(f"  Class {c}: total={n_c}, train={n_train_c}")

    # Normalize features and convert to torch tensors.  Loaders expose the
    # loop-free observed A; normalize_paper_adj owns the only self-loop
    # insertion for strict runs.  remove_self_loops remains defensive for
    # legacy/custom loaders that may still provide a diagonal.
    features = feature_norm(features)
    adj_observed_sp = remove_self_loops(adj_sp)
    adj_observed = sparse_mx_to_torch_sparse_tensor(adj_observed_sp).to(device).coalesce()
    # Legacy/joint runs may explicitly request the compatibility looped input;
    # strict paper runs always use the loop-free observed A above.
    adj_with_loops_sp = add_self_loops(adj_observed_sp)
    adj_with_loops = sparse_mx_to_torch_sparse_tensor(adj_with_loops_sp).to(device).coalesce()
    adj = adj_observed if strict_two_stage else adj_with_loops
    features = features.to(device)
    labels = labels.to(device)
    sensitive = sensitive.to(device)
    idx_train = idx_train.to(device)
    idx_val = idx_val.to(device)
    idx_test = idx_test.to(device)

    # Split masks are created before any label-conditioned augmentation so
    # validation and test labels cannot influence training-time features.
    train_mask = torch.zeros(n_nodes, dtype=torch.bool, device=device)
    val_mask = torch.zeros(n_nodes, dtype=torch.bool, device=device)
    test_mask = torch.zeros(n_nodes, dtype=torch.bool, device=device)
    train_mask[idx_train] = True
    val_mask[idx_val] = True
    test_mask[idx_test] = True

    # Shared cache identity.  The closure reads the current split digest: call
    # it before reduction for the 100%-label reference and after reduction for
    # the retrained ensemble.
    def _entropy_cache_base():
        return {
            'dataset': dataset_name,
            'backbone': conf.get('backbone', 'GRCN').upper(),
            'entropy_runs': conf.get('entropy_runs', 3),
            'entropy_epochs': conf.get('entropy_epochs', 200),
            'entropy_lr': conf.get('entropy_lr', 0.01),
            'entropy_seed': conf.get('entropy_seed', 42),
            'hidden': conf.get('n_hidden', 64),
            'dropout': conf.get('dropout', 0.5),
            'debias_alpha': conf.get('debias_alpha', 0.0),
            'class_weighting': 'none' if strict_two_stage else 'inverse_frequency',
            'adjacency_boundary': (
                'loop_free_observed_A_plus_identity_in_N'
                if strict_two_stage else 'compatibility_A_with_explicit_self_loops'
            ),
            'normalization': 'paper_N' if strict_two_stage else 'legacy_normalize_adj',
            'loader_split_seed': split_provenance.get('loader_split_seed'),
            'dataset_files_sha256': (conf.get('_dataset_provenance', {}) or {}).get('sha256'),
            'split_source': split_provenance.get('source'),
            'split_file_sha256': split_provenance.get('sha256'),
            'split_index_digest': split_provenance.get('index_digest'),
        }

    if _ratio_requested:
        from measure_utils import apply_minority_label_ratio, select_high_entropy_group
        # The reduced-label split is one fixed data intervention shared by all
        # outer training seeds.  Using _run_seed here would change the split on
        # every run, violate the fixed-split protocol, and trip the cross-run
        # split-integrity check.  This separate seed is an explicit implementation
        # assumption because the manuscript does not print a subsampling seed.
        _seed_for_ratio = conf.get('minority_ratio_seed', 42)
        if isinstance(_seed_for_ratio, bool) or not isinstance(_seed_for_ratio, int):
            raise ValueError('minority_ratio_seed must be an integer')
        if strict_two_stage:
            # Compute the 100%-label reference before touching idx_train.  Its
            # cache is exactly the normal ratio=1 cache, so subsequent ratio
            # runs and the baseline share one definition of h.
            _reference_inputs = _entropy_cache_base()
            _reference_inputs.update({
                'minority_label_ratio': 1.0,
                'minority_ratio_seed': None,
                'label_ratio_target_group': None,
                'label_ratio_reference_entropy_sha256': None,
            })
            _reference_fingerprint = stable_config_hash(_reference_inputs)
            _reference_dir = conf.get('entropy_dir', 'entropy/')
            os.makedirs(_reference_dir, exist_ok=True)
            _reference_path = Path(_reference_dir) / (
                f'{dataset_name}_{_reference_fingerprint}_entropy.pt'
            )
            _reference_entropy = None
            if _reference_path.is_file() and not conf.get('force_recompute_entropy', False):
                _reference_entropy = torch.load(_reference_path, map_location=device, weights_only=True)
                if _reference_entropy.numel() != n_nodes \
                        or not bool(torch.isfinite(_reference_entropy).all()):
                    _reference_entropy = None
            if _reference_entropy is None:
                print('\n[2/5] Computing 100%-label reference entropy to select group h...')
                _reference_entropy = compute_entropy_standalone(
                    features, adj, labels, train_mask, val_mask,
                    n_feat, n_class, device,
                    n_runs=conf.get('entropy_runs', 3),
                    n_epochs=conf.get('entropy_epochs', 200),
                    lr=conf.get('entropy_lr', 0.01),
                    hidden=conf.get('n_hidden', 64),
                    dropout=conf.get('dropout', 0.5),
                    class_weights=None,
                    base_seed=conf.get('entropy_seed', 42),
                    paper_strict=True,
                )
                torch.save(_reference_entropy, _reference_path)
            _high_group, _reference_means = select_high_entropy_group(
                _reference_entropy, sensitive
            )
            _reference_sha256 = tensor_sha256(_reference_entropy)
            _label_ratio_record.update({
                'high_entropy_group_h': _high_group,
                'other_group_ell': 1 - _high_group,
                'group_definition': 'higher mean expected entropy in the 100%-label K=3 reference ensemble',
                'reference_group_mean_entropy': {
                    str(group): float(value)
                    for group, value in _reference_means.items()
                },
                'reference_entropy_sha256': _reference_sha256,
                'reference_entropy_cache_file': _reference_path.name,
                'reference_entropy_cache_sha256': file_sha256(_reference_path),
                'reference_split_index_digest': _pre_ratio_split_digest,
                'reference_split_counts': _pre_ratio_split_counts,
            })
            del _reference_entropy
        else:
            # Compatibility-only legacy behavior; strict Section 6.10 never
            # takes this fixed-group shortcut.
            _high_group = 1
            _label_ratio_record.update({
                'high_entropy_group_h': 1,
                'other_group_ell': 0,
                'group_definition': 'legacy fixed g=1; not a strict paper measurement',
            })

        idx_train, _ratio_info = apply_minority_label_ratio(
            idx_train, sensitive, labels, _min_ratio, _seed_for_ratio,
            target_group=_high_group,
        )
        train_mask.zero_()
        train_mask[idx_train] = True
        split_provenance['index_digest'] = split_index_digest(
            idx_train, idx_val, idx_test
        )
        split_provenance['counts'] = {
            'train': int(len(idx_train)),
            'validation': int(len(idx_val)),
            'test': int(len(idx_test)),
        }
        split_provenance['pre_label_ratio_index_digest'] = _pre_ratio_split_digest
        split_provenance['modified_by_minority_label_ratio'] = _min_ratio
        _label_ratio_record.update(_ratio_info)
        _label_ratio_record['status'] = 'reduced_labels_applied'
        _label_ratio_record['modified_split_index_digest'] = split_provenance['index_digest']
        print(
            f"  [label_ratio={_min_ratio:g}] h=g{_high_group}, "
            f"kept={_ratio_info['n_train_h_kept']}/{_ratio_info['n_train_h_available']}, "
            f"ell=g{1 - _high_group} unchanged={_ratio_info['n_train_ell_unchanged']}"
        )

    # Input feature debiasing (v5: remove sensitive direction from features)
    debias_alpha = conf.get('debias_alpha', 0.0)  # 0 = disabled
    if debias_alpha > 0:
        with torch.no_grad():
            feat_0 = features[sensitive == 0].mean(dim=0)
            feat_1 = features[sensitive == 1].mean(dim=0)
            direction = feat_1 - feat_0
            direction = direction / direction.norm().clamp(min=1e-8)
            projection = (features @ direction).unsqueeze(1) * direction.unsqueeze(0)
            features = features - debias_alpha * projection
        print(f"  Feature debiasing applied (alpha={debias_alpha})")

    # v7: Counterfactual feature generation
    # Two modes:
    #   cf_mode='simple' (default): group-mean shift (delta = mean_1 - mean_0)
    #   cf_mode='label_cond': label-conditional counterfactual
    #     (delta per label y = mean(X|y,s=1) - mean(X|y,s=0))
    #     Preserves label semantics while flipping sensitive attribute
    cf_weight = conf.get('cf_weight', 0.0)  # 0 = disabled
    cf_mode = conf.get('cf_mode', 'simple')
    cf_shift_scale = conf.get('cf_shift_scale', 1.0)  # 1.0 = full flip, <1 = partial
    cf_features = None
    if cf_weight > 0:
        with torch.no_grad():
            s = sensitive.float().to(device)
            shift_sign = 1.0 - 2.0 * s.unsqueeze(1)  # [N,1]: +1 if s=0, -1 if s=1

            if cf_mode == 'label_cond':
                # Label-conditional: shift within same-label, opposite-group direction
                cf_features = features.clone()
                for y in torch.unique(labels[train_mask]):
                    y_mask = (labels == y) & train_mask
                    g0_mask = y_mask & (sensitive == 0)
                    g1_mask = y_mask & (sensitive == 1)
                    if g0_mask.sum() == 0 or g1_mask.sum() == 0:
                        continue
                    mean_g0 = features[g0_mask].mean(dim=0)
                    mean_g1 = features[g1_mask].mean(dim=0)
                    delta_y = (mean_g1 - mean_g0) * cf_shift_scale
                    # Only training nodes receive label-conditioned shifts.
                    affected = y_mask
                    shift_per_node = delta_y.unsqueeze(0) * shift_sign  # [N,F]
                    cf_features[affected] = features[affected] + shift_per_node[affected]
                print(f"  Counterfactual features generated (label_cond, weight={cf_weight}, scale={cf_shift_scale})")
            else:
                # Simple group-mean shift
                feat_0_mean = features[sensitive == 0].mean(dim=0)
                feat_1_mean = features[sensitive == 1].mean(dim=0)
                group_delta = (feat_1_mean - feat_0_mean) * cf_shift_scale
                cf_features = features + group_delta.unsqueeze(0) * shift_sign
                print(f"  Counterfactual features generated (simple, weight={cf_weight}, scale={cf_shift_scale})")

    # --- Compute or load entropy ---
    entropy_dir = conf.get('entropy_dir', 'entropy/')
    entropy_seed = conf.get('entropy_seed', 42)
    entropy_cache_inputs = _entropy_cache_base()
    entropy_cache_inputs.update({
        'minority_label_ratio': _min_ratio,
        'minority_ratio_seed': _seed_for_ratio if _ratio_requested else None,
        'label_ratio_target_group': _label_ratio_record.get('high_entropy_group_h'),
        'label_ratio_reference_entropy_sha256': _label_ratio_record.get(
            'reference_entropy_sha256'
        ),
    })
    entropy_fingerprint = stable_config_hash(entropy_cache_inputs)
    entropy_path = os.path.join(
        entropy_dir,
        f"{dataset_name}_{entropy_fingerprint}_entropy.pt",
    )
    os.makedirs(entropy_dir, exist_ok=True)

    entropy = None
    if os.path.exists(entropy_path) and not conf.get('force_recompute_entropy', False):
        print(f"\n[2/5] Loading pre-computed entropy from {entropy_path}")
        entropy = torch.load(entropy_path, map_location=device, weights_only=True)
        if entropy.numel() != n_nodes or not bool(torch.isfinite(entropy).all()):
            print("  Cached entropy has the wrong node count or non-finite values; recomputing it.")
            entropy = None

    if entropy is None:
        print(f"\n[2/5] Computing node entropy ({conf.get('entropy_runs', 3)} runs)...")
        # The strict entropy ensemble is an ordinary-CE probe.  Class weighting
        # is retained only for explicitly legacy runs and is recorded in the
        # cache fingerprint above.
        cw_ent = None
        if not strict_two_stage:
            train_labels_ent = labels[train_mask]
            class_counts_ent = torch.bincount(train_labels_ent, minlength=n_class).float()
            cw_ent = (1.0 / class_counts_ent.clamp(min=1))
            cw_ent = (cw_ent / cw_ent.sum() * n_class).to(device)
        entropy = compute_entropy_standalone(
            features, adj, labels, train_mask, val_mask,
            n_feat, n_class, device,
            n_runs=conf.get('entropy_runs', 3),
            n_epochs=conf.get('entropy_epochs', 200),
            lr=conf.get('entropy_lr', 0.01),
            hidden=conf.get('n_hidden', 64),
            dropout=conf.get('dropout', 0.5),
            class_weights=cw_ent,
            base_seed=entropy_seed,
            paper_strict=strict_two_stage,
        )
        torch.save(entropy, entropy_path)
        print(f"  Entropy saved to {entropy_path}")

    if strict_two_stage and not _ratio_requested \
            and conf.get('backbone', 'GRCN').upper() == 'GRCN' \
            and dataset_name.lower().replace('-', '').replace('_', '') in {'credita', 'syn2'}:
        from measure_utils import select_high_entropy_group
        _high_group, _reference_means = select_high_entropy_group(entropy, sensitive)
        _label_ratio_record.update({
            'high_entropy_group_h': _high_group,
            'other_group_ell': 1 - _high_group,
            'group_definition': 'higher mean expected entropy in this 100%-label K=3 ensemble',
            'reference_group_mean_entropy': {
                str(group): float(value) for group, value in _reference_means.items()
            },
            'reference_entropy_sha256': tensor_sha256(entropy),
            'reference_entropy_cache_file': Path(entropy_path).name,
            'reference_entropy_cache_sha256': file_sha256(Path(entropy_path)),
            'reference_split_index_digest': _pre_ratio_split_digest,
            'reference_split_counts': _pre_ratio_split_counts,
            'actual_ratio': 1.0,
            'modified_split_index_digest': split_provenance.get('index_digest'),
        })

    # Free GPU memory before model creation
    torch.cuda.empty_cache()
    print(f"  Entropy: mean={entropy.mean():.4f}, std={entropy.std():.4f}")
    entropy_record = {
        'cache_file': Path(entropy_path).name,
        'cache_fingerprint': entropy_fingerprint,
        'sha256': tensor_sha256(entropy),
        'cache_file_sha256': file_sha256(Path(entropy_path)),
        'ensemble_seeds': [
            entropy_seed + run * 100
            for run in range(conf.get('entropy_runs', 3))
        ],
        'split_index_digest': split_provenance.get('index_digest'),
        'split_file_sha256': split_provenance.get('sha256'),
        'label_ratio': _label_ratio_record,
    }
    expected_entropy_sha256 = conf.get('tuning_provenance', {}).get(
        'selected_entropy_sha256'
    )
    if (
        expected_entropy_sha256 is not None
        and entropy_record['sha256'] != expected_entropy_sha256
    ):
        raise RuntimeError(
            'entropy tensor differs from the validation-selected tuning artifact; '
            'rerun validation-only tuning before final test evaluation'
        )

    # Re-seed with run-specific seed after entropy computation
    # This ensures different runs produce different results
    run_seed = conf.get('_run_seed', conf.get('seed', 42))
    set_seed(run_seed, conf.get('deterministic', False))

    # --- Build model (dynamic backbone dispatch) ---
    # NOTE: diffusion paths have been removed; retain flag as False for
    # backward-compat with any remaining dead code referring to use_diffusion.
    use_diffusion = False
    backbone = conf.get('backbone', 'GRCN').upper()
    model_name = f"Fair{backbone}"
    print(f"\n[3/5] Building {model_name} model (backbone={backbone})...")

    if backbone == 'GRCN':
        from models.GRCN.fair_grcn import FairGRCN
        model = FairGRCN(
            n_nodes=n_nodes, n_feat=n_feat, n_class=n_class,
            entropy=entropy, sensitive=sensitive, conf=conf, device=device,
        ).to(device)
    elif backbone == 'PROGNN':
        from models.PROGNN.fair_prognn import FairPROGNN
        model = FairPROGNN(
            n_nodes=n_nodes, n_feat=n_feat, n_class=n_class,
            entropy=entropy, sensitive=sensitive, conf=conf, device=device,
        ).to(device)
    elif backbone == 'PROSE':
        from models.PROSE.fair_prose import FairPROSE
        model = FairPROSE(
            n_nodes=n_nodes, n_feat=n_feat, n_class=n_class,
            entropy=entropy, sensitive=sensitive, conf=conf, device=device,
        ).to(device)
    elif backbone == 'IDGL':
        from models.IDGL.fair_idgl import FairIDGL
        model = FairIDGL(
            n_nodes=n_nodes, n_feat=n_feat, n_class=n_class,
            entropy=entropy, sensitive=sensitive, conf=conf, device=device,
        ).to(device)
    elif backbone == 'SLAPS':
        from models.SLAPS.fair_slaps import FairSLAPS
        model = FairSLAPS(
            n_nodes=n_nodes, n_feat=n_feat, n_class=n_class,
            entropy=entropy, sensitive=sensitive, conf=conf, device=device,
        ).to(device)
    elif backbone == 'SUBLIME':
        from models.SUBLIME.fair_sublime import FairSUBLIME
        model = FairSUBLIME(
            n_nodes=n_nodes, n_feat=n_feat, n_class=n_class,
            entropy=entropy, sensitive=sensitive, conf=conf, device=device,
        ).to(device)
    else:
        raise NotImplementedError(
            f"Backbone '{backbone}' is not implemented in this artifact."
        )

    # The manuscript defines a two-stage protocol: first learn the backbone
    # structure/predictor, then freeze S and U while optimizing only the
    # predictor and FairU's epsilon/lambda parameters.  ``paper_strict`` is
    # explicit so legacy joint-training experiments cannot be mistaken for the
    # reported protocol.
    if strict_two_stage and not conf.get('freeze_backbone', False):
        raise ValueError(
            "paper_strict=true requires freeze_backbone=true so S and U are fixed"
        )

    # Stage one must bypass FairU entirely.  Otherwise threshold gates would
    # influence gradients of the GSL learner even though epsilon/lambda are not
    # part of the stage-one optimizer.
    _set_model_stage(model, 'backbone' if strict_two_stage else 'fairu')

    # Optional stage-1 fitting of the GSL backbone.  FairU's stage then treats
    # its resulting structure S as fixed.  Only training labels are used here.
    _pretrain_epochs = int(conf.get('backbone_pretrain_epochs', 0) or 0)
    if strict_two_stage and _pretrain_epochs < 1:
        raise ValueError(
            "paper_strict=true requires backbone_pretrain_epochs >= 1"
        )
    if conf.get('freeze_backbone', False) and _pretrain_epochs > 0 \
            and hasattr(model, 'unfreeze_backbone'):
        model.unfreeze_backbone()
        _set_model_stage(model, 'backbone' if strict_two_stage else 'fairu')
    # Efficiency recording for Section 6.12: synchronized per-epoch wall time
    # and peak CUDA memory.  Stage 1 includes its backbone objective, optimizer
    # step and SUBLIME bootstrap.  Stage 2 includes training, validation and a
    # selected-state CPU copy, but excludes final test and checkpoint file I/O.
    _efficiency = {
        'stage1_epoch_seconds': [],
        'stage2_epoch_seconds': [],
        'timing_scope': {
            'stage1': 'forward+backbone objective+backward+optimizer+bootstrap; CUDA synchronized',
            'stage2': 'training+validation+selected-state CPU copy; CUDA synchronized',
            'excluded': 'final test, checkpoint serialization and experiment-level setup',
        },
    }
    _cuda_device = torch.device(device) if 'cuda' in str(device) else None
    if _cuda_device is not None and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(_cuda_device)
    if _pretrain_epochs > 0:
        _pretrain_extra = []
        if hasattr(model, 'contrastive_parameters'):
            _pretrain_extra.extend(model.contrastive_parameters())
        if backbone == 'SUBLIME':
            # SUBLIME's structure learner is label-free; its classifier is not
            # part of the contrastive stage-one objective.
            _pretrain_params = _trainable_parameters(
                list(model.graph_parameters()) + _pretrain_extra
            )
            if not _pretrain_extra:
                raise RuntimeError('SUBLIME GCL parameters are missing')
        else:
            _pretrain_params = _trainable_parameters(
                list(model.base_parameters()) + list(model.graph_parameters())
                + _pretrain_extra
            )
        if _pretrain_params:
            _pretrain_opt = torch.optim.Adam(
                _pretrain_params,
                lr=conf.get('lr_graph', conf.get('lr', 0.01)),
                weight_decay=conf.get('weight_decay', 5e-4),
            )
            model.train()
            for _pt_epoch in range(_pretrain_epochs):
                if _cuda_device is not None and torch.cuda.is_available():
                    torch.cuda.synchronize(_cuda_device)
                _pt_t0 = time.perf_counter()
                _pretrain_opt.zero_grad()
                if backbone == 'SUBLIME':
                    # The paper describes SUBLIME as label-free structure
                    # learning.  Do not replace its GCL objective with CE.
                    _pt_loss = model.compute_contrastive_loss(features, adj)
                else:
                    _pt_output, _, _ = model(features, adj)
                    _pt_loss = F.cross_entropy(
                        _pt_output[train_mask], labels[train_mask])
                    # Keep each backbone's own structural pretraining objective
                    # in stage one.  These terms are absent from strict FairU.
                    if backbone == 'PROGNN' and hasattr(model, 'compute_graph_reg_loss'):
                        _pt_loss = _pt_loss + model.compute_graph_reg_loss()
                    if backbone == 'PROSE':
                        _pt_loss = _pt_loss + model.compute_contrastive_loss(features)
                        _pt_loss = _pt_loss + model.get_degree_loss()
                    if backbone == 'IDGL' and hasattr(model, 'get_iter_loss'):
                        _pt_loss = _pt_loss + model.get_iter_loss()
                    # SLAPS' denoising head belongs only to backbone pretraining.
                    if hasattr(model, 'get_dae_loss'):
                        _pt_loss = _pt_loss + float(conf.get('dae_weight', 0.01)) * model.get_dae_loss(features)
                if not torch.isfinite(_pt_loss.detach()):
                    raise RuntimeError(
                        f'{backbone} stage-1 loss became non-finite at epoch {_pt_epoch + 1}'
                    )
                _pt_loss.backward()
                _pretrain_opt.step()
                if backbone == 'SUBLIME':
                    model.maybe_bootstrap(_pt_epoch)
                if _cuda_device is not None and torch.cuda.is_available():
                    torch.cuda.synchronize(_cuda_device)
                _efficiency['stage1_epoch_seconds'].append(
                    time.perf_counter() - _pt_t0
                )
            print(f"  Backbone pretraining completed: {_pretrain_epochs} epochs")
        else:
            print("  Backbone pretraining skipped: no trainable parameters")

    if strict_two_stage:
        # Materialize the final backbone output S once in evaluation mode.  In
        # particular this preserves IDGL's completed iterative structure and
        # removes dropout/batch-norm noise before the freeze boundary.
        model.eval()
        _set_model_stage(model, 'backbone')
        with torch.no_grad():
            model(features, adj)

    # Enter FairU stage only after stage-one fitting is complete.  Adapters cache
    # a detached S on their first deterministic forward after this call.
    if conf.get('freeze_backbone', False):
        if not hasattr(model, 'freeze_backbone'):
            raise RuntimeError(f'{backbone} does not expose freeze_backbone()')
        model.freeze_backbone()
        if strict_two_stage:
            frozen = getattr(model, 'frozen_structure', None)
            if frozen is None:
                raise RuntimeError(
                    f'{backbone} did not materialize a frozen backbone structure S'
                )
            if hasattr(frozen, 'requires_grad') and frozen.requires_grad:
                raise RuntimeError(
                    f'{backbone} frozen structure S still requires gradients'
                )
    _set_model_stage(model, 'fairu')

    _sfs_enabled = conf.get('use_sfs')
    if _sfs_enabled is None:
        _sfs_enabled = conf.get('use_fairdrop', True)
    execution_branch = {
        'backbone': backbone,
        'paper_variant': conf.get('paper_variant'),
        'model_class': type(model).__name__,
        'paper_strict': strict_two_stage,
        'observed_adjacency': (
            'loop_free_A' if strict_two_stage else 'compatibility_A_with_explicit_self_loops'
        ),
        'normalization_contract': (
            'N(B)=D^-1/2(B+I)D^-1/2' if strict_two_stage
            else 'legacy_normalize_adj'
        ),
        'stage1_pretrain_epochs': _pretrain_epochs,
        'stage2_trainable_groups': ['predictor', 'epsilon', 'lambda']
            if strict_two_stage else ['joint_legacy'],
        'fair_refinement_class': type(model.fair_ungsl).__name__,
        'paper_tau': float(conf.get('tau', 2.0)),
        'paper_beta': float(conf.get('beta', 0.1)),
        'delta_eps': float(conf.get('delta_eps', 0.2)),
        'threshold_scope': conf.get('threshold_scope', 'node'),
        'sfs_enabled': bool(_sfs_enabled),
        'sfs_scope': conf.get('sfs_scope', 'same'),
        'phi_enabled': bool(conf.get('use_phi', True)),
        'backbone_structure_frozen': bool(conf.get('freeze_backbone', False)),
        'split_source': split_provenance.get('source'),
        'split_validated': bool(split_provenance.get('validated', False)),
        'split_index_digest': split_provenance.get('index_digest'),
        'split_file_sha256': split_provenance.get('sha256'),
        'split_counts': split_provenance.get('counts'),
    }
    if strict_two_stage:
        _frozen = model.frozen_structure
        execution_branch['frozen_structure_shape'] = list(_frozen.shape)
        execution_branch['frozen_structure_requires_grad'] = bool(
            getattr(_frozen, 'requires_grad', False)
        )
    if backbone == 'GRCN':
        execution_branch.update(getattr(model, 'execution_branch', {
            'structure_path': (
                'observed_graph_fallback_non_strict'
                if model.skip_graph_learning else 'dense_knn_graph_learning'
            ),
            'skip_graph_learning': bool(model.skip_graph_learning),
        }))
    elif backbone == 'PROGNN':
        execution_branch['structure_path'] = 'dense_free_adjacency'
    elif backbone == 'PROSE':
        execution_branch.update({
            'structure_path': (
                'induced_square_before_fairu' if strict_two_stage
                else 'node_anchor_non_strict'
            ),
            'anchor_count': int(model.anchor_num),
            'anchor_square_expansion': (
                'exact_native_message_passing_induction: '
                'row_normalized(R) @ column_normalized(R).T before FairU'
                if strict_two_stage else None
            ),
            'paper_square_max_nodes': (
                int(model.paper_square_max_nodes) if strict_two_stage else None
            ),
        })
    elif backbone == 'IDGL':
        execution_branch.update({
            'structure_path': (
                'induced_square_before_fairu'
                if strict_two_stage and model.scalable_run
                else 'node_anchor_non_strict' if model.scalable_run else 'dense'
            ),
            'anchor_count': int(model.num_anchors) if model.scalable_run else None,
            'anchor_square_expansion': (
                'exact_native_message_passing_induction: '
                'row_normalized(R) @ column_normalized(R).T before FairU'
                if strict_two_stage and model.scalable_run else None
            ),
            'paper_square_max_nodes': (
                int(model.paper_square_max_nodes)
                if strict_two_stage and model.scalable_run else None
            ),
        })
    elif backbone == 'SLAPS':
        execution_branch['structure_path'] = 'dense_mlp_knn'
    elif backbone == 'SUBLIME':
        execution_branch.update(getattr(model, 'execution_branch', {
            'structure_path': 'sublime_topk'
        }))

    # Optimizers (4 base + 1 optional diffusion)
    # Filter after freezing: strict stage two must not even place graph
    # parameters in an optimizer.  This also avoids empty Adam parameter groups
    # for optional adapters.
    _base_params = _trainable_parameters(model.base_parameters())
    _graph_params = _trainable_parameters(model.graph_parameters())
    _ungsl_params = _trainable_parameters(model.ungsl_parameters())
    _fair_params = _trainable_parameters(model.fairness_parameters())
    optim_base = torch.optim.Adam(
        _base_params,
        lr=conf.get('lr', 0.01),
        weight_decay=conf.get('weight_decay', 5e-4),
    ) if _base_params else None
    optim_graph = torch.optim.Adam(
        _graph_params,
        lr=conf.get('lr_graph', 0.01),
    ) if _graph_params else None
    optim_ungsl = torch.optim.Adam(
        _ungsl_params,
        lr=conf.get('ungsl_lr', 0.001),
    ) if _ungsl_params else None
    optim_fair = torch.optim.Adam(
        _fair_params,
        lr=conf.get('fair_lr', 0.001),
    ) if _fair_params else None

    if strict_two_stage and _graph_params:
        raise RuntimeError(
            f'{backbone} exposes trainable graph parameters after freeze_backbone()'
        )

    # Adversarial discriminator (v5: backbone-agnostic fairness)
    # Strict FairU stage has exactly the objective in Eq. (12): CE + SP/EO/
    # structure terms.  Legacy auxiliary objectives are disabled even when a
    # stale config contains their keys.
    adv_weight = 0.0 if strict_two_stage else conf.get('adv_weight', 0.0)
    discriminator = None
    optim_disc = None
    if adv_weight > 0:
        n_hidden = conf.get('n_hidden', 64)
        discriminator = SensitiveDiscriminator(n_hidden).to(device)
        optim_disc = torch.optim.Adam(
            discriminator.parameters(),
            lr=conf.get('disc_lr', 0.001),
        )
        print(f"  Adversarial debiasing enabled (weight={adv_weight})")

    # Fair Contrastive Learning (v8: sensitive-aware SupCon)
    fair_cl_weight = 0.0 if strict_two_stage else conf.get('fair_cl_weight', 0.0)
    fair_cl_head = None
    optim_fcl = None
    if fair_cl_weight > 0:
        n_hidden = conf.get('n_hidden', 64)
        fair_cl_head = FairContrastiveHead(
            hidden_dim=n_hidden,
            proj_dim=conf.get('fair_cl_proj_dim', 64),
            temperature=conf.get('fair_cl_temperature', 0.5),
            mode=conf.get('fair_cl_mode', 'supcon_sens'),
        ).to(device)
        optim_fcl = torch.optim.Adam(
            fair_cl_head.parameters(),
            lr=conf.get('fair_cl_lr', 0.001),
        )
        print(f"  Fair Contrastive enabled (weight={fair_cl_weight}, mode={conf.get('fair_cl_mode','supcon_sens')}, "
              f"temperature={conf.get('fair_cl_temperature',0.5)})")

    # 5th optimizer for diffusion parameters
    optim_diff = None
    if use_diffusion:
        optim_diff = torch.optim.Adam(
            model.diffusion_parameters(),
            lr=conf.get('diff_lr', 0.005),
        )
    # 6th optimizer for contrastive learning
    optim_cl = None
    cl_weight = 0.0
    if use_diffusion and hasattr(model, 'contrastive') and model.contrastive is not None:
        optim_cl = torch.optim.Adam(
            model.contrastive.parameters_list(),
            lr=conf.get('cl_lr', 0.001),
        )
        cl_weight = conf.get('cl_weight', 0.5)
        print(f"  Contrastive learning: cl_lr={conf.get('cl_lr', 0.001)}, cl_weight={cl_weight}")
    # PROSE contrastive learning optimizer
    if (not strict_two_stage) and backbone == 'PROSE' and hasattr(model, 'contrastive_parameters'):
        cl_params = model.contrastive_parameters()
        if cl_params:
            optim_cl = torch.optim.Adam(cl_params, lr=conf.get('lr_cl', 0.01),
                                         weight_decay=conf.get('w_decay_cl', 0.0))
            print(f"  PROSE contrastive: lr_cl={conf.get('lr_cl', 0.01)}")
    # Legacy placeholder retained for compatibility. Adversarial training uses
    # optim_disc and the configured adv_weight above.
    optim_adv = None

    # Fairness loss
    fair_loss_fn = FairnessLoss(
        alpha_sp=conf.get('fair_alpha_sp', 1.0),
        alpha_struct=conf.get('fair_alpha_struct', 1.0),
        alpha_max=conf.get('fair_alpha_max', 1.0),
        warmup_epochs=conf.get('fair_warmup_epochs', 50),
        alpha_eo=conf.get('fair_alpha_eo', 1.0),
        total_epochs=conf.get('n_epochs', 200),
        curriculum_kappa=conf.get('fair_curriculum_kappa', 10.0),
        curriculum_t0=conf.get('fair_curriculum_t0', 0.5),
        paper_epoch_indexing=strict_two_stage,
    )

    # Task loss.  Eq. (12) uses ordinary cross-entropy.  Keep the historical
    # inverse-frequency option for explicitly declared legacy runs, but force
    # a uniform weight vector in paper-strict mode so class weighting cannot
    # silently change the reported objective.
    # class_weight_strength: 0.0 = uniform, 1.0 = full inverse frequency
    cw_strength = (0.0 if strict_two_stage
                   else conf.get('class_weight_strength', 1.0))
    train_labels = labels[train_mask]
    class_counts = torch.bincount(train_labels, minlength=n_class).float()
    inv_freq = (1.0 / class_counts.clamp(min=1)).cpu()
    inv_freq = inv_freq / inv_freq.sum() * n_class  # normalize to sum=n_class
    uniform = torch.ones(n_class)
    class_weights = ((1 - cw_strength) * uniform + cw_strength * inv_freq).to(device)
    print(f"  Class weights (strength={cw_strength}): {class_weights.cpu().tolist()}")
    task_loss_fn = lambda output, target: F.cross_entropy(output, target, weight=class_weights)

    # --- Training ---
    n_epochs = conf.get('n_epochs', 200)
    model_selection = conf.get('model_selection', 'paper')
    valid_selection_modes = {'paper', 'algorithm1', 'tradeoff', 'best_val_acc'}
    if model_selection not in valid_selection_modes:
        raise ValueError(
            f"Unknown model_selection '{model_selection}'. "
            f"Choose one of {sorted(valid_selection_modes)}."
        )
    print(f"\n[4/5] Training for {n_epochs} epochs (selection: {model_selection})...")

    best_selection_score = float('-inf')
    best_state = None
    best_result = None
    selected = None
    patience = conf.get('patience', 100)
    patience_counter = 0
    epoch_history = []

    for epoch in range(n_epochs):
        if _cuda_device is not None and torch.cuda.is_available():
            torch.cuda.synchronize(_cuda_device)
        t0 = time.perf_counter()
        model.train()
        # ``Module.train()`` recursively toggles child modules.  Re-assert the
        # protocol stage so a frozen graph learner cannot silently return to
        # stochastic training mode between epochs.
        _set_model_stage(model, 'fairu')

        # Zero gradients
        if optim_base is not None:
            optim_base.zero_grad()
        if optim_graph is not None:
            optim_graph.zero_grad()
        if optim_ungsl is not None:
            optim_ungsl.zero_grad()
        if optim_diff is not None:
            optim_diff.zero_grad()
        if optim_cl is not None:
            optim_cl.zero_grad()
        if optim_fair is not None:
            optim_fair.zero_grad()
        if optim_disc is not None:
            optim_disc.zero_grad()
        if optim_fcl is not None:
            optim_fcl.zero_grad()

        # Forward pass
        output, adj_new, adj_final = model(features, adj)

        # Auxiliary forwards can replace model-side caches. Snapshot the
        # representation and PROSE graph produced by the primary task forward.
        primary_hidden = None
        if discriminator is not None or fair_cl_head is not None:
            primary_hidden = getattr(model.classifier, '_hidden', None)
            if primary_hidden is None:
                primary_hidden = getattr(model, '_last_hidden', None)
            if primary_hidden is None:
                enabled = []
                if discriminator is not None:
                    enabled.append('adv_weight')
                if fair_cl_head is not None:
                    enabled.append('fair_cl_weight')
                raise RuntimeError(
                    f"{backbone} did not expose a primary hidden representation "
                    f"required by: {', '.join(enabled)}"
                )
        primary_node_anchor_adj = (
            model._last_node_anchor_adj if backbone == 'PROSE' else None
        )

        # Task loss
        loss_task = task_loss_fn(output[train_mask], labels[train_mask])

        # Fairness loss (structure-level)
        # Mode F uses the fairness-path output for the fairness loss. GCN
        # weights are shared between the main and fairness paths, so its signal
        # propagates to main output through shared parameters.
        output_for_fair = output
        loss_task_fair = torch.tensor(0.0, device=device)
        if conf.get('fair_mode') == 'F' and hasattr(model, '_output_fair_cache') and model._output_fair_cache is not None:
            output_for_fair = model._output_fair_cache

        # Eq. (17): structure preservation is measured against the observed
        # adjacency A, not a group-connectivity proxy.  Anchor backbones may
        # return a rectangular structure; they expose a compatible reference
        # through ``_structure_reference`` when available.
        _adj_reference = getattr(model, '_structure_reference', adj)
        loss_fair = fair_loss_fn(
            output_for_fair, adj_new, sensitive, train_mask, epoch,
            labels=labels, observed_adj=_adj_reference,
            total_epochs=n_epochs,
        )

        # Contrastive loss (improves AUC via better representations)
        # Note: PROSE handles contrastive loss separately via model.compute_contrastive_loss()
        loss_cl = torch.tensor(0.0, device=device)
        if (not strict_two_stage) and backbone != 'PROSE' and optim_cl is not None and hasattr(model, 'contrastive') and model.contrastive is not None:
            if isinstance(adj_final, tuple):
                indices, values, shape = adj_final
                adj_fair_norm = normalize_adj_sparse(
                    torch.sparse_coo_tensor(indices, values.detach(), shape).coalesce())
            elif adj_final.is_sparse:
                adj_fair_norm = normalize_adj_sparse(adj_final.detach())
            else:
                adj_fair_norm = normalize_adj(adj_final.detach())

            adj_orig_norm = model._adj_norm_cache
            loss_cl = cl_weight * model.contrastive(
                model.classifier, features, adj_fair_norm, adj_orig_norm, train_mask
            )

        # PROGNN graph regularization (Frobenius + L1 + nuclear + smoothness)
        if (not strict_two_stage) and backbone == 'PROGNN':
            loss_graph_reg = model.compute_graph_reg_loss()
        else:
            loss_graph_reg = torch.tensor(0.0, device=device)

        # PROSE contrastive loss + degree regularization
        loss_prose = torch.tensor(0.0, device=device)
        if (not strict_two_stage) and backbone == 'PROSE':
            loss_prose = model.compute_contrastive_loss(features) + model.get_degree_loss()

        # IDGL iterative graph regularization + Mode G graph fairness loss
        loss_idgl = torch.tensor(0.0, device=device)
        if (not strict_two_stage) and backbone == 'IDGL':
            loss_idgl = model.get_iter_loss()
            if hasattr(model, 'get_graph_fair_loss'):
                gf_weight = conf.get('graph_fair_weight', 0.0)
                if gf_weight > 0:
                    loss_idgl = loss_idgl + gf_weight * model.get_graph_fair_loss()

        # SLAPS DAE loss (feature reconstruction self-supervision)
        # Joint training: DAE + task loss from epoch 1 (simpler than paper's two-phase)
        # The small dae_weight keeps DAE as auxiliary regularization, not dominant.
        loss_slaps = torch.tensor(0.0, device=device)
        if (not strict_two_stage) and backbone == 'SLAPS':
            dae_weight = conf.get('dae_weight', 0.01)
            loss_slaps = dae_weight * model.get_dae_loss(features)

        # Adversarial debiasing loss (v5)
        loss_adv = torch.tensor(0.0, device=device)
        if discriminator is not None:
            adv_alpha = fair_loss_fn.get_alpha(epoch)  # Same curriculum as fairness loss
            loss_adv = adv_weight * compute_adv_loss(
                discriminator, primary_hidden, sensitive, train_mask, alpha=adv_alpha)

        # v7: Counterfactual consistency loss
        # Force predictions to be invariant to sensitive attribute perturbation
        loss_cf = torch.tensor(0.0, device=device)
        if (not strict_two_stage) and cf_features is not None and cf_weight > 0:
            cf_alpha = fair_loss_fn.get_alpha(epoch)  # Same warmup schedule
            output_cf, _, _ = model(cf_features, adj)
            # MSE between predictions on original and counterfactual (training nodes only)
            if output.dim() == 1:
                loss_cf = cf_weight * cf_alpha * F.mse_loss(output[train_mask], output_cf[train_mask])
            else:
                probs = F.softmax(output, dim=1)
                probs_cf = F.softmax(output_cf, dim=1)
                loss_cf = cf_weight * cf_alpha * F.mse_loss(probs[train_mask], probs_cf[train_mask])

        # v8: Fair Supervised Contrastive Loss (Sensitive-aware SupCon)
        # Pulls same-label-different-sensitive nodes together,
        # pushes apart same-label-same-sensitive (avoid group homogeneity)
        loss_fcl = torch.tensor(0.0, device=device)
        if (not strict_two_stage) and fair_cl_head is not None and fair_cl_weight > 0:
            fcl_alpha = fair_loss_fn.get_alpha(epoch)  # Curriculum warmup
            loss_fcl = fair_cl_weight * fcl_alpha * fair_cl_head(
                primary_hidden, labels, sensitive, train_mask)

        # Total loss
        loss = (loss_task + loss_fair + loss_task_fair + loss_adv + loss_cl
                + loss_graph_reg + loss_prose + loss_idgl + loss_cf + loss_fcl + loss_slaps)

        # Backward
        loss.backward()

        # Gradient clipping for PROGNN (prevents FGP.Adj from diverging)
        if (not strict_two_stage) and backbone == 'PROGNN':
            torch.nn.utils.clip_grad_norm_(
                _trainable_parameters(model.graph_parameters()), max_norm=1.0
            )

        # Optimizer steps
        if optim_base is not None:
            optim_base.step()
        if optim_graph is not None:
            optim_graph.step()
        if optim_ungsl is not None:
            optim_ungsl.step()
        if optim_fair is not None:
            optim_fair.step()
        if optim_disc is not None:
            optim_disc.step()
        if optim_diff is not None:
            optim_diff.step()
        if optim_cl is not None:
            optim_cl.step()
        if optim_fcl is not None:
            optim_fcl.step()

        # PROGNN: project adjacency to [0, 1] after gradient step
        if (not strict_two_stage) and backbone == 'PROGNN':
            with torch.no_grad():
                model.fgp.Adj.data.clamp_(0, 1)

        # PROSE: structure bootstrapping
        if (not strict_two_stage) and backbone == 'PROSE':
            model.maybe_bootstrap(epoch, primary_node_anchor_adj)

        # --- Evaluation ---
        model.eval()
        with torch.no_grad():
            output_eval, adj_new_eval, _ = model(features, adj)

        train_metrics = compute_fairness_metrics(
            output_eval.detach(), labels, sensitive, train_mask
        )
        val_metrics = compute_fairness_metrics(
            output_eval.detach(), labels, sensitive, val_mask
        )

        # Record epoch history for Algorithm 1 selection
        if model_selection == 'algorithm1':
            save_interval = conf.get('alg1_save_interval', 5 if n_nodes > 50000 else 1)
            if epoch % save_interval == 0 or epoch == n_epochs - 1:
                epoch_history.append({
                    'epoch': epoch,
                    'acc': val_metrics['acc'],
                    'auc': val_metrics['auc'],
                    'f1': val_metrics['f1'],
                    'sp': val_metrics['sp'],
                    'eo': val_metrics['eo'],
                    'state_dict': state_dict_to_cpu(model),
                })

        # Checkpoint scores use validation metrics only. The paper score is
        # written in percentage units, equivalent to
        # 1 - ACC + delta_SP + delta_EO when all inputs are fractions.
        w_auc = conf.get('es_auc_weight', 2.0)
        w_fair = conf.get('es_fair_weight', 1.0)
        tradeoff = val_metrics['acc'] + w_auc * val_metrics['auc'] + val_metrics['f1'] \
                   - w_fair * (val_metrics['sp'] + val_metrics['eo'])
        paper_score = 100.0 - val_metrics['acc'] + val_metrics['sp'] + val_metrics['eo']

        if model_selection == 'paper':
            current_selection_score = -paper_score
        elif model_selection == 'best_val_acc':
            current_selection_score = val_metrics['acc']
        else:
            current_selection_score = tradeoff

        improve = ''
        if model_selection == 'paper':
            score_tied = (selected is not None and
                          abs(paper_score - selected['paper_score']) <= 1e-12)
            selection_improved = (
                selected is None or
                paper_score < selected['paper_score'] - 1e-12 or
                (
                    score_tied
                    and np.isfinite(val_metrics['auc'])
                    and (
                        not np.isfinite(selected['auc'])
                        or val_metrics['auc'] > selected['auc'] + 1e-12
                    )
                )
            )
        else:
            selection_improved = current_selection_score > best_selection_score

        if selection_improved:
            improve = '*'
            best_selection_score = current_selection_score
            if model_selection in ('paper', 'tradeoff', 'best_val_acc'):
                best_state = state_dict_to_cpu(model)
                selected = {
                    'epoch': epoch,
                    'acc': val_metrics['acc'],
                    'auc': val_metrics['auc'],
                    'f1': val_metrics['f1'],
                    'sp': val_metrics['sp'],
                    'eo': val_metrics['eo'],
                    'paper_score': paper_score,
                }
            best_result = val_metrics.copy()
            patience_counter = 0
        else:
            patience_counter += 1

        if (epoch + 1) % 10 == 0 or improve:
            if hasattr(model.fair_ungsl, 'lambdas'):
                lambda_mean = torch.sigmoid(model.fair_ungsl.lambdas).mean().item()
            elif hasattr(model.fair_ungsl, 'delta_eps_learnable'):
                lambda_mean = model.fair_ungsl.delta_eps_learnable.mean().item()
            else:
                lambda_mean = 0.0
            with torch.no_grad():
                val_preds = output_eval[val_mask].argmax(dim=1) if output_eval.dim() > 1 else (output_eval[val_mask] > 0).long()
                pred_dist = torch.bincount(val_preds, minlength=n_class)
                pred_str = '/'.join([str(int(pred_dist[c])) for c in range(n_class)])
            print(
                f"  Epoch {epoch + 1:4d} | "
                f"Loss {loss.item():.4f} | "
                f"Acc {val_metrics['acc']:.2f}% "
                f"AUC {val_metrics['auc']:.2f}% "
                f"F1 {val_metrics['f1']:.2f}% | "
                f"SP {val_metrics['sp']:.2f}% "
                f"EO {val_metrics['eo']:.2f}% | "
                f"Pred {pred_str} "
                f"lambda={lambda_mean:.3f} {improve}"
            )

        if _cuda_device is not None and torch.cuda.is_available():
            torch.cuda.synchronize(_cuda_device)
        _efficiency['stage2_epoch_seconds'].append(time.perf_counter() - t0)

        # Patience-based stopping only in tradeoff mode
        if model_selection == 'tradeoff' and patience_counter >= patience:
            print(f"  Early stopping at epoch {epoch + 1}")
            break

    # --- Model Selection ---
    if model_selection == 'algorithm1':
        selected = algorithm1_select(epoch_history)
        if selected is None:
            raise RuntimeError('No validation checkpoints were recorded.')
        best_state = selected['state_dict']
        print(f"\n  [Algorithm 1] Selected epoch {selected['epoch']+1}/{n_epochs}")
        print(f"    Val: ACC={selected['acc']:.2f}% AUC={selected['auc']:.2f}% "
              f"F1={selected['f1']:.2f}% | SP={selected['sp']:.2f}% EO={selected['eo']:.2f}%")
        epoch_history.clear()
    elif model_selection == 'paper':
        print(f"\n  [Paper rule] Selected epoch {selected['epoch']+1}/{n_epochs}")
        print(f"    Score={selected['paper_score']:.2f} | "
              f"ACC={selected['acc']:.2f}% SP={selected['sp']:.2f}% EO={selected['eo']:.2f}%")

    if best_state is None:
        raise RuntimeError('Training completed without a selectable checkpoint.')

    selected_validation = {
        key: float(selected[key])
        for key in ('acc', 'auc', 'f1', 'sp', 'eo')
    }
    if model_selection == 'paper':
        objective_name = 'minimize_100_minus_acc_plus_sp_plus_eo'
        objective_value = (
            100.0 - selected['acc'] + selected['sp'] + selected['eo']
        )
        objective_direction = 'minimize'
    elif model_selection == 'best_val_acc':
        objective_name = 'maximize_validation_accuracy'
        objective_value = selected['acc']
        objective_direction = 'maximize'
    elif model_selection == 'tradeoff':
        objective_name = 'maximize_weighted_validation_tradeoff'
        objective_value = (
            selected['acc']
            + conf.get('es_auc_weight', 2.0) * selected['auc']
            + selected['f1']
            - conf.get('es_fair_weight', 1.0) * (selected['sp'] + selected['eo'])
        )
        objective_direction = 'maximize'
    else:
        objective_name = 'algorithm1_utility_constraints_then_minimize_sp_plus_eo'
        objective_value = selected['sp'] + selected['eo']
        objective_direction = 'minimize'

    selection_record = {
        'mode': model_selection,
        'selected_epoch': int(selected['epoch'] + 1),
        'validation_metrics': selected_validation,
        'objective': objective_name,
        'objective_direction': objective_direction,
        'objective_value': float(objective_value),
    }
    if model_selection == 'algorithm1':
        selection_record['utility_ratio_schedule'] = [
            0.95, 0.94, 0.93, 0.92, 0.91, 0.90
        ]
        selection_record['selection_update_ratio'] = selected.get(
            'algorithm1_selection_update_ratio'
        )
        selection_record['fallback_to_initial_epoch'] = bool(
            selected.get('algorithm1_fallback', False)
        )

    # Efficiency record (Section 6.12).  Stage-1 is the backbone
    # pretraining loop; stage-2 is the FairU/main training loop.  Peak memory
    # covers both stages on the selected CUDA device.
    _s1 = _efficiency['stage1_epoch_seconds']
    _s2 = _efficiency['stage2_epoch_seconds']
    efficiency_record = {
        'stage1_epochs': len(_s1),
        'stage1_epoch_time_seconds_mean': (
            float(np.mean(_s1)) if _s1 else None
        ),
        'stage2_epochs': len(_s2),
        'stage2_epoch_time_seconds_mean': (
            float(np.mean(_s2)) if _s2 else None
        ),
        'peak_gpu_memory_mib': (
            float(torch.cuda.max_memory_allocated(_cuda_device) / (1024 ** 2))
            if _cuda_device is not None and torch.cuda.is_available() else None
        ),
        'efficiency_device': device,
    }

    # Checkpoint writing is deliberately opt-in.  Save the validation-selected
    # state before test evaluation so the exported graph and the reported test
    # metrics refer to exactly the same parameters.  The helper writes only
    # portable metadata; binary checkpoints remain outside the source release.
    checkpoint_info = save_selected_checkpoint(
        conf, best_state, entropy=entropy, selection=selection_record,
        execution_branch=execution_branch,
        split_provenance=split_provenance, entropy_record=entropy_record,
    )
    if checkpoint_info is not None:
        print(
            f"  Selected checkpoint saved: {checkpoint_info['path']} "
            f"(sha256={checkpoint_info['sha256']})"
        )

    if not conf.get('evaluate_test', True):
        validation_result = selected_validation.copy()
        validation_result['evaluation_split'] = 'validation'
        validation_result['model_selection'] = model_selection
        validation_result['selected_epoch'] = selected['epoch'] + 1
        validation_result['selection'] = selection_record
        validation_result['entropy'] = entropy_record
        validation_result['label_ratio'] = _label_ratio_record
        validation_result['execution_branch'] = execution_branch
        validation_result['split_provenance'] = split_provenance
        validation_result['checkpoint'] = checkpoint_info
        validation_result['efficiency'] = efficiency_record
        print("\n[5/5] Test evaluation disabled; returning validation metrics.")
        return validation_result

    # --- Test ---
    print(f"\n[5/5] Testing...")
    model.load_state_dict(best_state, strict=False)
    model.eval()

    with torch.no_grad():
        output_test, _, _ = model(features, adj)

    test_metrics = compute_fairness_metrics(
        output_test.detach(), labels, sensitive, test_mask
    )

    # Per-class prediction distribution on test set
    with torch.no_grad():
        test_preds = output_test[test_mask].argmax(dim=1) if output_test.dim() > 1 else (output_test[test_mask] > 0).long()
        test_pred_dist = torch.bincount(test_preds, minlength=n_class)
        test_true_dist = torch.bincount(labels[test_mask], minlength=n_class)

    print(f"\n{'=' * 70}")
    print(f"  {dataset_name} Results:")
    print(f"  Acc={test_metrics['acc']:.2f}%  AUC={test_metrics['auc']:.2f}%  F1={test_metrics['f1']:.2f}%  |  SP={test_metrics['sp']:.2f}%  EO={test_metrics['eo']:.2f}%")
    print(f"  Test true dist: {test_true_dist.cpu().tolist()}, pred dist: {test_pred_dist.cpu().tolist()}")
    # v3 diagnostics: print beta_s1 and mu when the backbone exposes them.
    if hasattr(model.fair_ungsl, 'beta_minority'):
        with torch.no_grad():
            b_s1_eff = model.fair_ungsl._beta_s1().item()
        bm_raw = model.fair_ungsl.beta_minority.item()
        b0 = model.fair_ungsl.Beta
        mu = getattr(model.fair_ungsl, 'mu', None)
        constrained = getattr(model.fair_ungsl, 'beta_minority_constrained', False)
        print(f"  [v3 diag] beta_s0 (fixed)={b0:.4f}  beta_s1 (effective)={b_s1_eff:+.4f}  "
              f"beta_s1 (raw)={bm_raw:+.4f}  mu={mu}  constrained={constrained}")
    print(f"{'=' * 70}")

    test_metrics['evaluation_split'] = 'test'
    test_metrics['model_selection'] = model_selection
    test_metrics['selected_epoch'] = selected['epoch'] + 1
    test_metrics['selection'] = selection_record
    test_metrics['entropy'] = entropy_record
    test_metrics['label_ratio'] = _label_ratio_record
    test_metrics['execution_branch'] = execution_branch
    test_metrics['split_provenance'] = split_provenance
    test_metrics['checkpoint'] = checkpoint_info
    test_metrics['efficiency'] = efficiency_record

    # === dump extra metrics patch ===
    _dump_path = conf.get('dump_extra_path')
    if _dump_path:
        try:
            from measure_utils import dump_extra_metrics
            _extra = dump_extra_metrics(
                model, features, adj, entropy, sensitive, _dump_path, conf=conf,
                high_entropy_group=_label_ratio_record.get('high_entropy_group_h'),
            )
            if _extra:
                test_metrics.update(_extra)
        except Exception as _e:
            if strict_two_stage:
                raise RuntimeError(
                    f'strict message-flow diagnostics failed: {_e}'
                ) from _e
            print(f"  [dump_extra_metrics] skipped for legacy run: {_e}")
    # === end patch ===

    return test_metrics


# ============================================================
# Main
# ============================================================

def set_seed(seed, deterministic=False):
    """Set random seeds and optional deterministic backend behavior."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = bool(deterministic)
        torch.backends.cudnn.benchmark = not bool(deterministic)
    torch.use_deterministic_algorithms(bool(deterministic), warn_only=True)


def main():
    config_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    config_parser.add_argument('--config', type=str, default=None,
                               help='Path to a JSON configuration file')
    config_args, _ = config_parser.parse_known_args()

    file_conf = {}
    config_input_provenance = None
    if config_args.config:
        if not os.path.isfile(config_args.config):
            config_parser.error(f"configuration file not found: {config_args.config}")
        try:
            config_bytes = Path(config_args.config).read_bytes()
            file_conf = json.loads(config_bytes.decode('utf-8'))
            config_input_provenance = {
                'sha256': hashlib.sha256(config_bytes).hexdigest(),
                'size_bytes': len(config_bytes),
            }
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            config_parser.error(f"cannot read configuration: {error}")
        if not isinstance(file_conf, dict):
            config_parser.error('configuration root must be a JSON object')

    parser = argparse.ArgumentParser(
        description='FairU-GSL training',
        parents=[config_parser],
        allow_abbrev=False,
    )
    parser.add_argument('--dataset', type=str, default='germanA',
                        choices=['german', 'germanA', 'bail', 'bailA', 'credit', 'creditA', 'pokec_z', 'pokec_n', 'nba', 'syn1', 'syn2', 'sport', 'occupation'],
                        help='Dataset name (eight *A/NBA/Pokec/synthetic datasets are bundled)')
    parser.add_argument('--data_root', type=str, default='dataset/',
                        help='Root directory for datasets')
    parser.add_argument('--split_file', type=str, default=None,
                        help=(
                            'Optional repository-relative split_indices.npz '
                            'with a required SHA-256 sidecar and dataset/label '
                            'fingerprints'
                        ))
    parser.add_argument('--backbone', type=str, default=None,
                        choices=['GRCN', 'PROGNN', 'PROSE', 'IDGL', 'SLAPS', 'SUBLIME'],
                        help='Runnable GSL backbone (default: config value or GRCN)')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to use')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--n_runs', type=int, default=5,
                        help='Number of experiment runs')
    parser.add_argument('--deterministic', action=argparse.BooleanOptionalAction,
                        default=False, help='Request deterministic PyTorch kernels')
    parser.add_argument('--freeze_backbone', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Freeze the backbone structure during FairU stage')
    parser.add_argument('--paper_strict', action=argparse.BooleanOptionalAction,
                        default=False,
                        help='Use the manuscript two-stage protocol (freeze S/U)')
    parser.add_argument('--paper_variant', type=str, default=None,
                        help=(
                            "Protocol marker: main, ungsl_control, or an "
                            "explicit ablation_* identifier"
                        ))
    parser.add_argument('--backbone_pretrain_epochs', type=int, default=0,
                        help='Optional pretraining epochs before freezing S')

    # Model hyperparameters (can be overridden by config file)
    parser.add_argument('--n_epochs', type=int, default=200)
    parser.add_argument('--n_hidden', type=int, default=64)
    parser.add_argument('--dropout', type=float, default=0.5)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--lr_graph', type=float, default=0.01)
    parser.add_argument('--weight_decay', type=float, default=5e-4)
    parser.add_argument('--k', type=int, default=20,
                        help='KNN neighbors for graph learning')
    parser.add_argument('--fusion_ratio', type=float, default=0.5,
                        help='Weight for learned graph in fusion')

    # UnGSL parameters
    parser.add_argument('--init_value', type=float, default=0.5)
    parser.add_argument('--beta', type=float, default=0.1)
    parser.add_argument('--ungsl_lr', type=float, default=0.001)
    parser.add_argument('--delta_eps', type=float, default=0.2)
    parser.add_argument('--use_fairdrop', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--use_sfs', action=argparse.BooleanOptionalAction,
                        default=None,
                        help='Alias for the paper stochastic floor sampler')
    parser.add_argument('--tau', type=float, default=2.0,
                        help='Fixed paper gate scale (must equal 2)')
    parser.add_argument('--threshold_scope', type=str, default='node',
                        choices=['node', 'group'],
                        help='Recipient-node epsilon (paper) or explicit ablation scope')

    # Fairness parameters
    parser.add_argument('--lambda_init', type=float, default=0.0)
    parser.add_argument('--fair_lr', type=float, default=0.001)
    parser.add_argument('--fair_alpha_sp', type=float, default=1.0)
    parser.add_argument('--fair_alpha_struct', type=float, default=1.0)
    parser.add_argument('--fair_alpha_eo', type=float, default=1.0)
    parser.add_argument('--fair_alpha_max', type=float, default=1.0)
    parser.add_argument('--fair_warmup_epochs', type=int, default=50)
    parser.add_argument('--fair_curriculum_kappa', type=float, default=10.0)
    parser.add_argument('--fair_curriculum_t0', type=float, default=0.5)
    parser.add_argument('--fair_mode', type=str, default='default',
                        choices=['default', 'D', 'E', 'F', 'G'])
    parser.add_argument('--use_phi', action=argparse.BooleanOptionalAction,
                        default=True)
    parser.add_argument('--model_selection', type=str, default='paper',
                        choices=['paper', 'algorithm1', 'tradeoff', 'best_val_acc'])
    parser.add_argument('--evaluate_test', action=argparse.BooleanOptionalAction,
                        default=True,
                        help='Disable during hyperparameter search to avoid test access')

    # Entropy
    parser.add_argument('--entropy_runs', type=int, default=3)
    parser.add_argument('--entropy_epochs', type=int, default=200)
    parser.add_argument('--entropy_lr', type=float, default=0.01)
    parser.add_argument('--entropy_seed', type=int, default=42)
    parser.add_argument('--force_recompute_entropy',
                        action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        '--minority_label_ratio', type=float, default=1.0,
        help=(
            'Section 6.10 group-h label-retention ratio; strict runs allow '
            '0.8/0.6/0.4/0.2 on GRCN CreditA or Syn-2'
        ),
    )
    parser.add_argument(
        '--minority_ratio_seed', type=int, default=42,
        help=(
            'fixed subsampling seed shared by all outer runs of one label-ratio '
            'intervention; independent of the five training seeds'
        ),
    )
    parser.add_argument('--patience', type=int, default=100)
    parser.add_argument('--results_dir', type=str, default='results/')
    parser.add_argument('--run_name', type=str, default=None,
                        help='Optional stable name for the output JSON')
    parser.add_argument(
        '--checkpoint_dir', type=str, default=None,
        help=(
            'Optional directory for one selected CPU checkpoint per outer '
            'seed; binary checkpoints are not part of the anonymous source '
            'release'
        ),
    )

    # Configuration values become defaults; explicitly supplied CLI values win.
    validate_file_config(parser, file_conf)
    parser.set_defaults(**file_conf)
    args = parser.parse_args()

    conf = file_conf.copy()
    conf.update(vars(args))
    if args.config:
        print(f"Loaded config from {args.config}")

    conf['backbone'] = (conf.get('backbone') or 'GRCN').upper()
    # Persist one canonical protocol marker so aliases cannot split result
    # aggregation into visually different method names.
    try:
        _variant = normalized_paper_variant(conf.get('paper_variant'))
    except ValueError as error:
        parser.error(str(error))
    if _variant is not None:
        conf['paper_variant'] = _variant
    elif conf.get('paper_strict') is True:
        # A strict run without an explicit intervention marker is the main
        # protocol by default.  This makes result metadata auditable while
        # still forcing intentional fixed-component changes to carry a named
        # control/ablation marker through semantic_config_errors().
        conf['paper_variant'] = 'main'
    runnable_backbones = {'GRCN', 'PROGNN', 'PROSE', 'IDGL', 'SLAPS', 'SUBLIME'}
    if conf['backbone'] not in runnable_backbones:
        parser.error(
            f"backbone {conf['backbone']!r} has no end-to-end runner; "
            f"choose one of {sorted(runnable_backbones)}"
        )
    supplied_keys = set(file_conf) | explicit_cli_keys(parser, sys.argv[1:])
    semantic_errors = semantic_config_errors(
        conf['backbone'], conf, explicit_keys=supplied_keys
    )
    if semantic_errors:
        parser.error('; '.join(semantic_errors))
    positive_integer_keys = ('n_runs', 'n_epochs', 'n_hidden', 'k', 'entropy_runs',
                             'entropy_epochs')
    invalid_positive = [key for key in positive_integer_keys if conf[key] < 1]
    if invalid_positive:
        parser.error(
            'configuration value(s) must be positive: ' + ', '.join(invalid_positive)
        )
    if conf['patience'] < 0:
        parser.error('patience must be non-negative')
    if conf.get('backbone_pretrain_epochs', 0) < 0:
        parser.error('backbone_pretrain_epochs must be non-negative')
    if conf.get('paper_strict', False):
        if not conf.get('freeze_backbone', False):
            parser.error('paper_strict=true requires freeze_backbone=true')
        if conf.get('backbone_pretrain_epochs', 0) < 1:
            parser.error(
                'paper_strict=true requires backbone_pretrain_epochs >= 1'
            )
    if not 0.0 <= conf['dropout'] <= 1.0:
        parser.error('dropout must be between 0 and 1')
    if conf['entropy_lr'] <= 0:
        parser.error('entropy_lr must be positive')
    checkpoint_dir_value = conf.get('checkpoint_dir')
    if checkpoint_dir_value is not None:
        if not isinstance(checkpoint_dir_value, str) or not checkpoint_dir_value.strip():
            parser.error('checkpoint_dir must be a non-empty path string when supplied')

    # Device
    if not torch.cuda.is_available() and 'cuda' in conf['device']:
        print("CUDA not available, using CPU")
        conf['device'] = 'cpu'
    device = conf['device']

    try:
        source_provenance = training_source_manifest()
        dataset_provenance = dataset_file_manifest(
            conf.get('data_root', 'dataset/'), conf['dataset']
        )
    except OSError as error:
        parser.error(str(error))

    # Resolve an optional fixed split early so a typo cannot consume GPU time.
    # The full semantic validation (sidecar plus dataset/label/sensitive
    # fingerprints) is repeated inside train_fair_grcn after loading tensors.
    split_file_value = conf.get('split_file')
    if split_file_value is not None:
        if not isinstance(split_file_value, str) or not split_file_value.strip():
            parser.error('split_file must be a non-empty path string when supplied')
        split_probe = Path(split_file_value)
        if not split_probe.is_absolute():
            split_probe = (Path.cwd() / split_probe).resolve()
        if not split_probe.is_file():
            parser.error(f'fixed split file not found: {split_probe}')
        if split_probe.suffix.lower() != '.npz':
            parser.error('split_file must point to a .npz archive')
        if split_probe.is_absolute() and Path(split_file_value).is_absolute():
            # Absolute paths are usable for local diagnostics, but are never
            # portable in a submitted artifact; release validation will flag
            # them in persisted configs.
            print('Warning: split_file is an absolute path; use a repository-relative path for release artifacts')

    tuning_provenance = conf.get('tuning_provenance')
    if tuning_provenance is not None:
        if not isinstance(tuning_provenance, dict):
            parser.error('tuning_provenance must be a JSON object')
        try:
            verify_tuning_artifacts(
                tuning_provenance, Path(__file__).resolve().parent
            )
        except ValueError as error:
            parser.error(str(error))
        required_hashes = {
            'source_manifest_sha256': source_provenance['sha256'],
            'selected_dataset_sha256': dataset_provenance['sha256'],
        }
        for key, observed in required_hashes.items():
            expected = tuning_provenance.get(key)
            if not isinstance(expected, str) or not re.fullmatch(r'[0-9a-f]{64}', expected):
                parser.error(f'tuning_provenance.{key} must be a lowercase SHA-256')
            if expected != observed:
                parser.error(
                    f'tuning_provenance.{key} does not match the current artifact; '
                    'rerun validation-only tuning before final test evaluation'
                )
        expected_entropy_hash = tuning_provenance.get('selected_entropy_sha256')
        if (
            not isinstance(expected_entropy_hash, str)
            or not re.fullmatch(r'[0-9a-f]{64}', expected_entropy_hash)
        ):
            parser.error(
                'tuning_provenance.selected_entropy_sha256 must be a lowercase SHA-256'
            )
        expected_scientific_hash = tuning_provenance.get(
            'frozen_scientific_config_sha256'
        )
        if (
            not isinstance(expected_scientific_hash, str)
            or not re.fullmatch(r'[0-9a-f]{64}', expected_scientific_hash)
        ):
            parser.error(
                'tuning_provenance.frozen_scientific_config_sha256 must be '
                'a lowercase SHA-256'
            )
        if expected_scientific_hash != scientific_config_hash(conf):
            parser.error(
                'the scientific configuration differs from the selected tuning '
                'winner; rerun validation-only tuning before final test evaluation'
            )
        if not conf.get('evaluate_test', True):
            parser.error('a frozen best_config must enable final test evaluation')
        expected_final_runs = tuning_provenance.get('final_runs')
        if conf['n_runs'] != expected_final_runs:
            parser.error(
                'n_runs does not match tuning_provenance.final_runs for final evaluation'
            )
    conf['_dataset_provenance'] = dataset_provenance

    # Resolve the output path before expensive training and refuse collisions.
    output_only_keys = {
        'config', 'data_root', 'entropy_dir', 'results_dir', 'run_name',
        'dump_extra_path', 'checkpoint_dir',
    }
    effective_conf = effective_config(conf)
    config_snapshot = {
        key: value
        for key, value in effective_conf.items()
        if not key.startswith('_') and key not in output_only_keys
    }
    config_sha256 = stable_config_hash(config_snapshot, length=64)
    scientific_config_sha256 = scientific_config_hash(conf)
    config_fingerprint = config_sha256[:12]
    requested_name = conf.get('run_name')
    if requested_name:
        run_id = re.sub(r'[^A-Za-z0-9_.-]+', '-', str(requested_name)).strip('-')
        if not run_id:
            parser.error('run_name must contain at least one letter, number, dot, or dash')
    else:
        timestamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S-%f')
        run_id = f"{timestamp}_{config_fingerprint}"

    results_dir = os.path.join(
        conf.get('results_dir', 'results/'),
        conf['backbone'].lower(),
        conf['dataset'],
    )
    os.makedirs(results_dir, exist_ok=True)
    results_file = os.path.join(results_dir, f"{run_id}.json")
    if os.path.exists(results_file):
        parser.error(
            f"refusing to overwrite existing result file: {results_file}; "
            "choose a unique --run_name or --results_dir"
        )

    # Run experiments
    all_results = []
    run_seeds = []
    split_provenance_record = None
    experiment_started = time.time()
    for run in range(conf['n_runs']):
        print(f"\n{'#' * 60}")
        print(f"# Run {run + 1}/{conf['n_runs']}")
        print(f"{'#' * 60}")

        run_seed = conf['seed'] + run * 1000
        run_seeds.append(run_seed)
        set_seed(run_seed, conf.get('deterministic', False))
        run_conf = conf.copy()
        run_conf['_run_seed'] = run_seed
        run_started = time.time()
        result = train_fair_grcn(run_conf, device)
        try:
            current_source = training_source_manifest()
            current_dataset = dataset_file_manifest(
                conf.get('data_root', 'dataset/'), conf['dataset']
            )
        except OSError as error:
            raise RuntimeError(
                'cannot revalidate training inputs after an outer run'
            ) from error
        if current_source['sha256'] != source_provenance['sha256']:
            raise RuntimeError(
                'training source files changed during the experiment; '
                'discard this run and restart from a stable source tree'
            )
        if current_dataset['sha256'] != dataset_provenance['sha256']:
            raise RuntimeError(
                'selected dataset files changed during the experiment; '
                'discard this run and restart from stable input files'
            )
        result['seed'] = run_seed
        result['runtime_seconds'] = time.time() - run_started
        current_split = result.get('split_provenance')
        if current_split is not None:
            if split_provenance_record is None:
                split_provenance_record = current_split
            elif current_split.get('index_digest') != split_provenance_record.get('index_digest'):
                raise RuntimeError(
                    'split indices changed between outer runs; restart from a stable split artifact'
                )
        all_results.append(result)

    # Summary
    metrics_keys = ['acc', 'auc', 'f1', 'sp', 'eo']
    summary = {}
    print(f"\n{'=' * 70}")
    print(f"  SUMMARY: FairU-GSL on {conf['dataset']} ({conf['n_runs']} runs)")
    print(f"  {'Metric':<12} {'Mean':>8} {'Std':>8}")
    print(f"  {'-'*26}")
    for k in metrics_keys:
        vals = [r[k] for r in all_results]
        m, s = np.mean(vals), np.std(vals)
        summary[k] = {'mean': float(m), 'std': float(s)}
        direction = 'higher' if k in ['acc', 'auc', 'f1'] else 'lower'
        print(f"  {k.upper():<5} ({direction:<6}) {m:>7.2f}% +/- {s:.2f}%")
    print(f"{'=' * 70}")

    result_payload = {
        'schema_version': 2,
        'metadata': {
            'created_at_utc': datetime.now(timezone.utc).isoformat(),
            'runtime_seconds': time.time() - experiment_started,
            'config_sha256': config_sha256,
            'config_sha256_prefix': config_fingerprint,
            'scientific_config_sha256': scientific_config_sha256,
            'run_seeds': run_seeds,
            'python_version': platform.python_version(),
            'platform': platform.platform(),
            'torch_version': torch.__version__,
            'cuda_available': torch.cuda.is_available(),
            'cuda_version': torch.version.cuda,
            'device': device,
            'evaluation_split': 'test' if conf.get('evaluate_test', True) else 'validation',
            'deterministic_requested': bool(conf.get('deterministic', False)),
            'config_scope': (
                'effective parser defaults plus supplied JSON/CLI keys; '
                'inactive backbone defaults are removed; '
                'backbone-internal conf.get defaults are not expanded'
            ),
            'paper_variant': conf.get('paper_variant'),
            'split_index_digest': (
                split_provenance_record or {}
            ).get('index_digest'),
            'split_file_sha256': (
                split_provenance_record or {}
            ).get('sha256'),
        },
        'config': config_snapshot,
        'provenance': {
            'config_input': config_input_provenance,
            'source': source_provenance,
            'dataset': dataset_provenance,
            'split': split_provenance_record,
        },
        'runs': all_results,
        'summary': summary,
    }
    serialized_result = json.dumps(result_payload, indent=2, default=str) + '\n'
    try:
        result_file = open(results_file, 'x', encoding='utf-8')
    except FileExistsError:
        parser.error(
            f"refusing to overwrite existing result file: {results_file}; "
            "choose a unique --run_name or --results_dir"
        )
    with result_file:
        result_file.write(serialized_result)
    print(f"Results saved to {results_file}")


if __name__ == '__main__':
    main()
