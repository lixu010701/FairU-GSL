"""Diagnostics for the DASFAA message-flow and group-label-ratio experiments.

The group-label-ratio intervention is defined relative to group h, the group
with higher mean expected entropy in the 100%-label reference ensemble.  The
caller must supply that fixed group when reducing labels; this module never
assumes that h is sensitive group 1.

Gate suppression is measured from FairU's represented-edge gate diagnostics,
not inferred from final edge weights.  Message flow is measured on the exact
normalized prediction operator supplied by the caller (N(Ahat) for strict runs).
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
import torch


def _numpy(value: Any, *, dtype=None) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _group_entropy_means(entropy, sensitive) -> dict[int, float]:
    e = _numpy(entropy, dtype=np.float64).reshape(-1)
    s = _numpy(sensitive).reshape(-1)
    if e.size != s.size or not set(np.unique(s)).issubset({0, 1}):
        raise ValueError("entropy and binary sensitive vectors must have equal length")
    result = {}
    for group in (0, 1):
        values = e[s == group]
        if values.size == 0 or not np.isfinite(values).all():
            raise ValueError(f"group {group} has no finite entropy observations")
        result[group] = float(values.mean())
    return result


def select_high_entropy_group(entropy, sensitive) -> tuple[int, dict[int, float]]:
    """Return h from the supplied 100%-label entropy, rejecting an exact tie."""
    means = _group_entropy_means(entropy, sensitive)
    if means[0] == means[1]:
        raise ValueError(
            "the two groups have identical mean entropy; the paper's group h "
            "is not defined without an explicit reviewed tie-breaking protocol"
        )
    return (1 if means[1] > means[0] else 0), means


def apply_minority_label_ratio(
    idx_train,
    sensitive,
    labels,
    ratio,
    seed,
    target_group=None,
):
    """Keep a stratified fraction of group-h training labels only.

    ``target_group`` is h, selected once from the 100%-label reference run.
    Group ell, validation, and test indices are unchanged.  Per-class
    stratification is retained from the historical implementation and made
    explicit in the returned provenance; it is not silently presented as a
    detail printed in the manuscript.
    """
    if isinstance(ratio, bool) or not np.isfinite(float(ratio)) \
            or not 0.0 < float(ratio) <= 1.0:
        raise ValueError("label ratio must be a finite number in (0, 1]")
    ratio = float(ratio)
    if target_group not in (0, 1):
        raise ValueError(
            "target_group must be the fixed high-entropy group h in {0, 1}; "
            "do not default to g=1"
        )
    target_group = int(target_group)
    other_group = 1 - target_group

    original = _numpy(idx_train, dtype=np.int64).reshape(-1)
    sens = _numpy(sensitive).reshape(-1)
    labs = _numpy(labels).reshape(-1)
    if original.size and (original.min() < 0 or original.max() >= sens.size):
        raise IndexError("training index is outside the node range")
    if np.unique(original).size != original.size:
        raise ValueError("training indices must be unique")

    other = original[sens[original] == other_group]
    target = original[sens[original] == target_group]
    rng = np.random.default_rng(int(seed))
    kept_parts = []
    per_class = {}
    for raw_class in sorted(np.unique(labs[target])):
        class_id = int(raw_class)
        candidates = target[labs[target] == class_id]
        # Keep at least one member of every class present in group h.  The
        # actual ratio is reported, so rounding can never be mistaken for an
        # exact global percentage when a class is small.
        n_keep = min(
            candidates.size,
            max(1, int(round(candidates.size * ratio))),
        )
        chosen = np.asarray(
            rng.choice(candidates, size=n_keep, replace=False), dtype=np.int64
        )
        kept_parts.append(chosen)
        per_class[str(class_id)] = {
            "available": int(candidates.size),
            "kept": int(n_keep),
        }
    kept = (
        np.sort(np.concatenate(kept_parts))
        if kept_parts else np.empty((0,), dtype=np.int64)
    )
    dropped = np.setdiff1d(target, kept, assume_unique=False)
    new_idx = np.sort(np.concatenate((other, kept)))
    info = {
        "requested_ratio": ratio,
        "actual_ratio": float(kept.size / target.size) if target.size else float("nan"),
        "sampling": "uniform_without_replacement_within_each_class_present_in_group_h",
        "sampling_status": "implementation_detail_not_specified_in_the_manuscript",
        "selection_seed": int(seed),
        "selection_seed_status": (
            "fixed implementation assumption shared across outer training seeds; "
            "not specified in the manuscript"
        ),
        "high_entropy_group_h": target_group,
        "other_group_ell": other_group,
        "n_train_h_available": int(target.size),
        "n_train_h_kept": int(kept.size),
        "n_train_h_dropped": int(dropped.size),
        "n_train_ell_unchanged": int(other.size),
        "per_class_h": per_class,
        "kept_h_indices": kept.tolist(),
        "dropped_h_indices": dropped.tolist(),
        "unchanged_ell_indices": np.sort(other).tolist(),
        "resulting_train_indices": new_idx.tolist(),
        # Explicit legacy-count aliases, not group-selection semantics.
        "n_train_g0": int((sens[original] == 0).sum()),
        "n_train_g1_available": int((sens[original] == 1).sum()),
    }
    if torch.is_tensor(idx_train):
        return torch.as_tensor(new_idx, dtype=idx_train.dtype, device=idx_train.device), info
    return new_idx, info


def _coalesce_sparse_to_arrays(adj):
    if isinstance(adj, tuple):
        if len(adj) != 3:
            raise ValueError("COO input must be (indices, values, shape)")
        indices, values, shape = adj
        if tuple(int(item) for item in shape) != (int(shape[0]), int(shape[0])):
            raise ValueError("message/edge diagnostics require a square graph")
    elif torch.is_tensor(adj) and adj.is_sparse:
        adj = adj.coalesce()
        indices, values = adj.indices(), adj.values()
    elif torch.is_tensor(adj):
        if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
            raise ValueError("message/edge diagnostics require a square graph")
        nz = adj.nonzero(as_tuple=False)
        indices = nz.t()
        values = adj[nz[:, 0], nz[:, 1]]
    else:
        raise TypeError("graph must be a torch tensor or COO tuple")
    return (
        _numpy(indices[0], dtype=np.int64),
        _numpy(indices[1], dtype=np.int64),
        _numpy(values, dtype=np.float64),
    )


def extract_edge_metrics(adj, sensitive):
    """Describe represented refined weights; no gate state is inferred here."""
    recipient, sender, values = _coalesce_sparse_to_arrays(adj)
    s = _numpy(sensitive).reshape(-1)
    sr, ss = s[recipient], s[sender]
    masks = {
        "majmaj": (sr == 0) & (ss == 0),
        "minmin": (sr == 1) & (ss == 1),
        "cross": sr != ss,
    }

    def median(mask):
        selected = values[mask]
        return float(np.median(selected)) if selected.size else None

    def safe_ratio(numerator, denominator):
        if numerator is None or denominator in (None, 0):
            return None
        return float(numerator / denominator)

    med_maj = median(masks["majmaj"])
    med_min = median(masks["minmin"])
    med_cross = median(masks["cross"])
    return {
        "median_majmaj": med_maj,
        "median_minmin": med_min,
        "median_cross": med_cross,
        "cross_over_maj": safe_ratio(med_cross, med_maj),
        "min_over_maj": safe_ratio(med_min, med_maj),
        "n_edges_majmaj": int(masks["majmaj"].sum()),
        "n_edges_minmin": int(masks["minmin"].sum()),
        "n_edges_cross": int(masks["cross"].sum()),
        "edge_weight_semantics": "represented refined weights before N(Ahat); not gate diagnostics",
    }


def extract_gate_metrics(diagnostics, sensitive):
    """Compute suppression/pass rates on represented non-zero backbone edges."""
    if not diagnostics:
        raise ValueError("FairU gate diagnostics are empty")
    represented = _numpy(diagnostics["represented_nonzero"], dtype=bool)
    floor = _numpy(diagnostics["gate_floor"], dtype=bool)
    passed = _numpy(diagnostics["gate_pass"], dtype=bool)
    s = _numpy(sensitive).reshape(-1)
    if "indices" in diagnostics:
        indices = diagnostics["indices"]
        recipient = _numpy(indices[0], dtype=np.int64)
        sender = _numpy(indices[1], dtype=np.int64)
    else:
        anchors = _numpy(diagnostics["anchor_nodes"], dtype=np.int64).reshape(-1)
        if represented.ndim != 2 or represented.shape[1] != anchors.size:
            raise ValueError("anchor diagnostics need [N,R] states and R anchor IDs")
        recipient = np.repeat(np.arange(represented.shape[0]), anchors.size)
        sender = np.tile(anchors, represented.shape[0])
        represented = represented.reshape(-1)
        floor = floor.reshape(-1)
        passed = passed.reshape(-1)
    if not (represented.shape == floor.shape == passed.shape == recipient.shape == sender.shape):
        raise ValueError("gate diagnostic arrays have inconsistent shapes")
    if np.any(floor & passed) or np.any((floor | passed) & ~represented):
        raise ValueError("gate diagnostics contain inconsistent edge states")
    sr, ss = s[recipient], s[sender]
    masks = {
        "majmaj": represented & (sr == 0) & (ss == 0),
        "minmin": represented & (sr == 1) & (ss == 1),
        "cross": represented & (sr != ss),
    }
    result = {"gate_state_source": "FairU last_diagnostics on represented non-zero backbone entries"}
    for name, mask in masks.items():
        total = int(mask.sum())
        n_floor = int((mask & floor).sum())
        n_pass = int((mask & passed).sum())
        if total and n_floor + n_pass != total:
            raise ValueError(f"gate states do not partition represented {name} entries")
        suppression = n_floor / total if total else None
        pass_rate = n_pass / total if total else None
        result.update({
            f"n_represented_{name}": total,
            f"n_suppressed_{name}": n_floor,
            f"n_passed_{name}": n_pass,
            f"suppression_rate_{name}": suppression,
            f"pass_rate_{name}": pass_rate,
            f"suppression_percent_{name}": 100.0 * suppression if suppression is not None else None,
            f"pass_percent_{name}": 100.0 * pass_rate if pass_rate is not None else None,
        })
    return result


def extract_message_flow_metrics(normalized_adj, sensitive):
    """Measure cross-group received weight on N(Ahat), including self-loops.

    Row i is recipient i and column j is sender j.  The primary share is the
    unweighted mean of recipient-level cross-group shares over recipients with
    positive total received weight.  A pooled ratio of all received weights is
    also returned to make the aggregation choice auditable.
    """
    recipient, sender, values = _coalesce_sparse_to_arrays(normalized_adj)
    s = _numpy(sensitive).reshape(-1)
    n_nodes = s.size
    if values.size and not np.isfinite(values).all():
        raise ValueError("normalized message weights must be finite")
    if values.size and (values < 0).any():
        raise ValueError("normalized message weights must be non-negative")
    cross = s[recipient] != s[sender]
    total = np.bincount(recipient, weights=values, minlength=n_nodes)
    cross_weight = np.bincount(
        recipient, weights=values * cross.astype(np.float64), minlength=n_nodes
    )
    valid = total > 0
    if not valid.any():
        raise ValueError("N(Ahat) has no recipient with positive received weight")
    per_recipient = np.full(n_nodes, np.nan, dtype=np.float64)
    per_recipient[valid] = cross_weight[valid] / total[valid]
    mean_share = float(np.nanmean(per_recipient))
    pooled_share = float(cross_weight.sum() / total.sum())
    result = {
        "message_operator": "caller-supplied N(Ahat); row=recipient, column=sender; self-loops included",
        "message_aggregation": "unweighted mean over recipients with positive total received weight",
        "n_message_recipients": int(valid.sum()),
        "cross_group_message_share": mean_share,
        "cross_group_message_percent": 100.0 * mean_share,
        "cross_group_message_share_pooled": pooled_share,
        "cross_group_message_percent_pooled": 100.0 * pooled_share,
        "cross_group_message_share_median": float(np.nanmedian(per_recipient)),
        "received_message_weight_total": float(total.sum()),
        "received_cross_group_weight_total": float(cross_weight.sum()),
    }
    for group in (0, 1):
        mask = valid & (s == group)
        share = float(np.nanmean(per_recipient[mask])) if mask.any() else None
        result[f"cross_group_message_share_recipient_g{group}"] = share
        result[f"cross_group_message_percent_recipient_g{group}"] = (
            100.0 * share if share is not None else None
        )
    return result


def extract_entropy_metrics(entropy, sensitive, high_entropy_group=None):
    """Report mean group entropy and the paper's fixed h-minus-ell gap."""
    e = _numpy(entropy, dtype=np.float64).reshape(-1)
    s = _numpy(sensitive).reshape(-1)
    means = _group_entropy_means(e, s)
    if high_entropy_group is None:
        high_entropy_group = 1 if means[1] > means[0] else 0
        definition = "higher mean entropy in the supplied vector"
    else:
        if high_entropy_group not in (0, 1):
            raise ValueError("high_entropy_group must be 0 or 1")
        definition = "fixed from the 100%-label reference ensemble"
    h = int(high_entropy_group)
    ell = 1 - h
    return {
        "entropy_g0": means[0],
        "entropy_g1": means[1],
        "high_entropy_group_h": h,
        "other_group_ell": ell,
        "entropy_group_definition": definition,
        "entropy_h": means[h],
        "entropy_ell": means[ell],
        "entropy_gap": means[h] - means[ell],
        "entropy_gap_g1_minus_g0": means[1] - means[0],
    }


def dump_extra_metrics(
    model,
    features,
    adj,
    entropy,
    sensitive,
    save_path,
    conf=None,
    high_entropy_group=None,
):
    """Run deterministic evaluation and save paper-aligned diagnostics.

    Strict diagnostics fail loudly if gate or normalized-graph information is
    missing.  Silently emitting partial metrics would make a message-flow plot
    look complete when its underlying execution path was not the paper's.
    """
    conf = dict(conf or {})
    strict = conf.get("paper_strict") is True
    model.eval()
    with torch.no_grad():
        _, refined, _ = model(features, adj)
        if refined is None:
            raise RuntimeError("model did not return its refined structure")
        if strict:
            from gcn import normalize_paper_adj
            normalized = normalize_paper_adj(refined)
            operator = "N(Ahat)=D^-1/2(Ahat+I)D^-1/2"
        else:
            from gcn import normalize_adj
            normalized = normalize_adj(refined)
            operator = "legacy normalize_adj; not a strict paper measurement"

    record = {"message_flow_operator": operator}
    record.update(extract_entropy_metrics(
        entropy, sensitive, high_entropy_group=high_entropy_group
    ))
    record.update(extract_edge_metrics(refined, sensitive))
    record.update(extract_message_flow_metrics(normalized, sensitive))

    fairu_enabled = bool(getattr(model, "_fairu_enabled", True))
    if fairu_enabled:
        diagnostics = getattr(model.fair_ungsl, "last_diagnostics", {})
        record.update(extract_gate_metrics(diagnostics, sensitive))
    else:
        record["gate_state_source"] = "no gate in this backbone-stage diagnostic"

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
    print(
        f"  [extra_metrics] dumped to {save_path}: "
        f"entropy_gap={record['entropy_gap']:.4f}, "
        f"cross_message={record['cross_group_message_percent']:.4f}%"
    )
    return record
