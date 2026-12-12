"""FairU-GSL refinement from the submitted paper.

The edge convention is S[i, j] = the message sent by node j to recipient i.
The recipient owns epsilon[i] and lambda[i]; the sender contributes
confidence[j] = exp(-u[j]).  This module contains no graph learner and no
predictor.  It only transforms a fixed non-negative backbone structure, which
makes the frozen-S/frozen-U contract explicit and testable.

The experimental ``fair_mode='E'`` branch replaces the fixed cross-group
offset with a learnable per-recipient offset initialized from
``delta_eps_init`` and omits the separate phi modulation.  It is retained for
declared ablations only; the paper's main path is ``fair_mode='default'``.

For every represented directed edge (i, j), the paper defines

  epsilon_ij = epsilon[i] - delta_eps * abs(g[i] - g[j])
  q = 2 * sigmoid(confidence[j] - epsilon_ij) when the argument is non-negative
      and beta otherwise.

During training, the main SFS rule replaces q by Bernoulli(beta) only for
same-group floor edges (``sfs_scope='same'``).  The explicitly named Table 5
ablation ``sfs_scope='all'`` samples every floor edge, including cross-group
ones.  Evaluation always restores the deterministic floor.  The deterministic
FairU output additionally multiplies q by

  phi = 1 - sigmoid(lambda[i]) * abs(g[i]-g[j]) * (1-confidence[j]).

The paper fixes tau=2, beta=0.1 and delta_eps=0.2 for the main experiments.
beta and delta_eps remain constructor arguments so documented ablations can be
represented, but callers should record any departure from those fixed values.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch import nn


PAPER_TAU = 2.0
PAPER_BETA = 0.1
PAPER_DELTA_EPS = 0.2


def _as_vector(value, name: str, n: int, device: torch.device) -> torch.Tensor:
    result = torch.as_tensor(value, dtype=torch.float32, device=device).reshape(-1)
    if result.numel() != n:
        raise ValueError(f"{name} must contain {n} values, got {result.numel()}")
    if not torch.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return result


def _validate_inputs(entropy: torch.Tensor, sensitive: torch.Tensor) -> None:
    if (entropy < 0).any():
        raise ValueError("entropy must be non-negative")
    if not torch.all((sensitive == 0) | (sensitive == 1)):
        raise ValueError("sensitive must be binary and encoded as 0/1")


def _validate_hyperparameters(beta: float, tau: float, delta_eps: float) -> None:
    if not 0.0 < beta < 1.0:
        raise ValueError(f"beta must be in (0, 1), got {beta}")
    if abs(float(tau) - PAPER_TAU) > 1e-12:
        raise ValueError(f"the paper fixes tau={PAPER_TAU:g}; got {tau}")
    if not math.isfinite(float(delta_eps)) or float(delta_eps) < 0.0:
        raise ValueError("delta_eps must be a finite non-negative value")


_INTEGER_INDEX_DTYPES = {
    torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
}


def _validate_coo(
    indices: torch.Tensor,
    values: torch.Tensor,
    shape,
    n_nodes: int,
    *,
    reject_duplicates: bool,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int]]:
    """Validate the public COO tuple contract used by sparse FairU.

    A tuple is an interchange format, so unlike a PyTorch sparse tensor it has
    no implicit ``coalesce`` operation.  Rejecting duplicate coordinates keeps
    the result independent of tuple ordering and prevents two callers from
    assigning different meanings to the same edge.
    """
    if not torch.is_tensor(indices) or not torch.is_tensor(values):
        raise TypeError("COO indices and values must be torch tensors")
    if indices.ndim != 2 or indices.shape[0] != 2:
        raise ValueError("COO indices must have shape [2, E]")
    if indices.dtype not in _INTEGER_INDEX_DTYPES:
        raise TypeError("COO indices must use an integer dtype")
    if values.ndim != 1 or values.numel() != indices.shape[1]:
        raise ValueError("COO values must have shape [E]")
    if values.is_complex() or not values.is_floating_point():
        raise TypeError("COO values must use a real floating-point dtype")
    try:
        shape_tuple = tuple(int(item) for item in shape)
    except (TypeError, ValueError) as error:
        raise ValueError("COO shape must contain two integer dimensions") from error
    if len(shape_tuple) != 2 or shape_tuple[0] != n_nodes \
            or shape_tuple[1] != n_nodes:
        raise ValueError(
            f"COO shape must be square with {n_nodes} nodes, got {shape_tuple}"
        )
    if values.numel():
        if not torch.isfinite(values).all():
            raise ValueError("COO values contain non-finite values")
        if (values < 0).any():
            raise ValueError("COO values must be non-negative")
        row, col = indices[0].long(), indices[1].long()
        if (
            int(row.min()) < 0 or int(row.max()) >= n_nodes
            or int(col.min()) < 0 or int(col.max()) >= n_nodes
        ):
            raise IndexError("COO index is outside the node range")
        if reject_duplicates:
            keys = row * n_nodes + col
            if torch.unique(keys).numel() != keys.numel():
                raise ValueError("COO tuple contains duplicate coordinates")
    return indices, values, shape_tuple


def _edge_factors(
    indices: torch.Tensor,
    values: torch.Tensor,
    thresholds: torch.Tensor,
    lambdas: torch.Tensor,
    confidence: torch.Tensor,
    sensitive: torch.Tensor,
    *,
    beta: float,
    tau: float,
    delta_eps,
    training: bool,
    use_sfs: bool,
    use_phi: bool,
    threshold_scope: str = "node",
    sfs_scope: str = "same",
):
    """Compute edge factors without allocating a square matrix.

    indices[0] is always the recipient and indices[1] the sender.
    threshold_scope='group' is retained solely for the explicitly documented
    ablation; the paper setting is 'node'.
    """
    if indices.ndim != 2 or indices.shape[0] != 2:
        raise ValueError("indices must have shape [2, E]")
    if values.ndim != 1 or values.numel() != indices.shape[1]:
        raise ValueError("values must have one value per represented edge")
    n = confidence.numel()
    row = indices[0].long()
    col = indices[1].long()
    if row.numel() and (
        int(row.min()) < 0 or int(row.max()) >= n
        or int(col.min()) < 0 or int(col.max()) >= n
    ):
        raise IndexError("edge index is outside the node range")
    cross = (sensitive[row] - sensitive[col]).abs()
    if threshold_scope == "node":
        recipient_threshold = thresholds[row]
    elif threshold_scope == "group":
        if thresholds.numel() != 2:
            raise ValueError("group threshold scope requires two thresholds")
        recipient_threshold = thresholds[sensitive[row].long()]
    else:
        raise ValueError("threshold_scope must be 'node' or 'group'")

    sender_confidence = confidence[col]
    # ``delta_eps`` is scalar for the paper path and a length-N tensor for
    # experimental mode E (one learnable offset per recipient). Indexing at
    # represented edges preserves sparse memory use and gradients.
    if torch.is_tensor(delta_eps):
        if delta_eps.ndim != 1 or delta_eps.numel() != n:
            raise ValueError(
                "learnable delta_eps must contain one value per node"
            )
        edge_delta_eps = delta_eps.to(values.device)[row]
    else:
        edge_delta_eps = values.new_tensor(float(delta_eps))
    argument = sender_confidence - recipient_threshold + edge_delta_eps * cross
    q_tilde = torch.where(
        argument >= 0,
        tau * torch.sigmoid(argument),
        values.new_full(argument.shape, beta),
    )

    # Eq. (9): the main method samples only non-zero same-group floor entries.
    # Table 5's separate ``SFS (all)`` ablation also samples cross-group floor
    # entries.  Keep these as explicit, mutually exclusive protocol branches.
    floor = (argument < 0) & (values != 0)
    if sfs_scope == "same":
        floor_to_sample = floor & (cross == 0)
    elif sfs_scope == "all":
        floor_to_sample = floor
    else:
        raise ValueError("sfs_scope must be 'same' or 'all'")
    if training and use_sfs:
        sample = torch.bernoulli(values.new_full(q_tilde.shape, beta))
        q_train = torch.where(floor_to_sample, sample, q_tilde)
    else:
        q_train = q_tilde

    if use_phi:
        phi = 1.0 - torch.sigmoid(lambdas[row]) * cross * (1.0 - sender_confidence)
    else:
        phi = torch.ones_like(q_tilde)
    gate_floor = floor
    gate_pass = (argument >= 0) & (values != 0)
    return values * q_train * phi, q_tilde, q_train, phi, gate_floor, gate_pass


class _SquareFairU(nn.Module):
    """Shared dense/sparse implementation for square structures."""

    def __init__(self, n_nodes: int, entropy, sensitive, conf: Optional[dict], device):
        super().__init__()
        self.n_nodes = int(n_nodes)
        if self.n_nodes <= 0:
            raise ValueError("n_nodes must be positive")
        cfg = dict(conf or {})
        dev = torch.device(device)
        entropy = _as_vector(entropy, "entropy", self.n_nodes, dev)
        sensitive = _as_vector(sensitive, "sensitive", self.n_nodes, dev)
        _validate_inputs(entropy, sensitive)

        self.fair_mode = str(cfg.get("fair_mode", "default"))
        self.tau = float(cfg.get("tau", PAPER_TAU))
        self.Beta = float(cfg.get("beta", PAPER_BETA))
        self.beta = self.Beta
        self.delta_eps = float(cfg.get("delta_eps", PAPER_DELTA_EPS))
        _validate_hyperparameters(self.Beta, self.tau, self.delta_eps)
        self.threshold_scope = str(cfg.get("threshold_scope", "node"))
        if self.threshold_scope not in {"node", "group"}:
            raise ValueError("threshold_scope must be 'node' or 'group'")
        threshold_count = 2 if self.threshold_scope == "group" else self.n_nodes

        self.thresholds = nn.Parameter(torch.full(
            (threshold_count,), float(cfg.get("init_value", 0.5)), device=dev))
        if self.fair_mode == "E":
            # Experimental mode E learns one cross-group offset per recipient
            # and replaces the separate phi modulation.
            delta_init = float(cfg.get("delta_eps_init", 0.0))
            if not math.isfinite(delta_init):
                raise ValueError("delta_eps_init must be finite")
            self.delta_eps_learnable = nn.Parameter(torch.full(
                (self.n_nodes,), delta_init, device=dev))
        else:
            self.lambdas = nn.Parameter(torch.full(
                (self.n_nodes,), float(cfg.get("lambda_init", 0.0)), device=dev))
        self.register_buffer("entropy", entropy)
        self.register_buffer("confidence_vector", torch.exp(-entropy))
        self.register_buffer("uncertainty_vector", 1.0 - torch.exp(-entropy))
        self.register_buffer("sensitive", sensitive)

        # use_fairdrop is the historical CLI spelling for SFS.
        use_sfs = cfg.get("use_sfs", None)
        if use_sfs is None:
            use_sfs = cfg.get("use_fairdrop", True)
        self.use_sfs = bool(use_sfs)
        self.use_fairdrop = self.use_sfs
        self.sfs_scope = str(cfg.get("sfs_scope", "same"))
        if self.sfs_scope not in {"same", "all"}:
            raise ValueError("sfs_scope must be 'same' or 'all'")
        self.use_phi = bool(cfg.get("use_phi", True))
        self._phi_enabled = self.use_phi and self.fair_mode != "E"
        self.last_diagnostics: dict[str, torch.Tensor] = {}

    def _edge_view(self, adjacency):
        if isinstance(adjacency, tuple):
            if len(adjacency) != 3:
                raise ValueError("COO tuple must be (indices, values, shape)")
            indices, values, shape = adjacency
            if not torch.is_tensor(indices) or not torch.is_tensor(values):
                raise TypeError("COO indices and values must be torch tensors")
            indices = indices.to(self.thresholds.device)
            values = values.to(self.thresholds.device)
            indices, values, shape = _validate_coo(
                indices, values, shape, self.n_nodes,
                reject_duplicates=True,
            )
            return indices, values, shape, "tuple"
        if not torch.is_tensor(adjacency):
            raise TypeError("adjacency must be a torch.Tensor or COO tuple")
        if adjacency.is_sparse:
            coalesced = adjacency.coalesce()
            indices, values, shape = _validate_coo(
                coalesced.indices(), coalesced.values(), coalesced.shape,
                self.n_nodes, reject_duplicates=False,
            )
            return (
                indices, values, shape, "sparse",
            )
        if adjacency.ndim != 2 or adjacency.shape != (self.n_nodes, self.n_nodes):
            raise ValueError(
                f"dense adjacency must have shape "
                f"[{self.n_nodes}, {self.n_nodes}]"
            )
        if adjacency.is_complex() or not adjacency.is_floating_point():
            raise TypeError("dense adjacency must use a real floating-point dtype")
        if adjacency.numel() and not torch.isfinite(adjacency).all():
            raise ValueError("dense adjacency contains non-finite values")
        if adjacency.numel() and (adjacency < 0).any():
            raise ValueError("dense adjacency must be non-negative")
        indices = adjacency.nonzero(as_tuple=False).t().contiguous()
        values = (
            adjacency[indices[0], indices[1]]
            if indices.numel() else adjacency.new_empty((0,))
        )
        return indices, values, (self.n_nodes, self.n_nodes), "dense"

    @staticmethod
    def _restore(indices, values, shape, kind):
        if kind == "tuple":
            return indices, values, shape
        if kind == "sparse":
            return torch.sparse_coo_tensor(
                indices, values, shape, device=values.device
            ).coalesce()
        result = values.new_zeros(shape)
        if values.numel():
            result[indices[0], indices[1]] = values
        return result

    def _refine(self, adjacency, *, use_psi: bool, use_phi: Optional[bool],
                training: Optional[bool]):
        indices, values, shape, kind = self._edge_view(adjacency)
        if training is None:
            training = bool(self.training)
        if use_phi is None:
            use_phi = self.use_phi
        # Mode E replaces the fixed offset/phi pair with a learnable offset.
        use_phi = bool(use_phi) and self.fair_mode != "E"
        delta_eps = (
            self.delta_eps_learnable
            if self.fair_mode == "E"
            else self.delta_eps
        )
        lambdas = getattr(self, "lambdas", None)
        if use_psi:
            refined, q_tilde, q_train, phi, gate_floor, gate_pass = _edge_factors(
                indices, values, self.thresholds, lambdas,
                self.confidence_vector, self.sensitive,
                beta=self.Beta, tau=self.tau, delta_eps=delta_eps,
                training=bool(training), use_sfs=self.use_sfs,
                use_phi=bool(use_phi), threshold_scope=self.threshold_scope,
                sfs_scope=self.sfs_scope,
            )
        else:
            row, col = indices[0].long(), indices[1].long()
            cross = (self.sensitive[row] - self.sensitive[col]).abs()
            if use_phi:
                if lambdas is None:
                    raise RuntimeError("phi requires lambda parameters")
                phi = (
                    1.0 - torch.sigmoid(lambdas[row]) * cross
                    * self.uncertainty_vector[col]
                )
            else:
                phi = torch.ones_like(values)
            q_tilde = torch.ones_like(values)
            q_train = q_tilde
            refined = values * phi
        self.last_diagnostics = {
            "indices": indices,
            "q_tilde": q_tilde,
            "q_train": q_train,
            "phi": phi,
            # Gate state is defined on represented non-zero backbone entries,
            # before multiplication by backbone weights or normalization.
            "gate_floor": gate_floor
            if use_psi else torch.zeros_like(values, dtype=torch.bool),
            "gate_pass": gate_pass
            if use_psi else values != 0,
            "represented_nonzero": values != 0,
        }
        return self._restore(indices, refined, shape, kind)

    def forward(self, adjacency):
        return self._refine(
            adjacency, use_psi=True, use_phi=self.use_phi, training=None
        )

    def apply_psi_only(self, adjacency):
        return self._refine(
            adjacency, use_psi=True, use_phi=False, training=None
        )

    def apply_phi_only(self, adjacency):
        return self._refine(
            adjacency, use_psi=False, use_phi=self.use_phi, training=None
        )

    def ungsl_parameters(self):
        return [self.thresholds]

    def fairness_parameters(self):
        if self.fair_mode == "E":
            return [self.delta_eps_learnable]
        return [self.lambdas]

    def edge_factors(self, indices: torch.Tensor, training: Optional[bool] = None):
        """Return q_tilde, q_train and phi for formula/unit tests."""
        edge_values = self.thresholds.new_ones(indices.shape[1])
        _, q_tilde, q_train, phi, _, _ = _edge_factors(
            indices.to(self.thresholds.device), edge_values, self.thresholds,
            getattr(self, "lambdas", None), self.confidence_vector, self.sensitive,
            beta=self.Beta, tau=self.tau,
            delta_eps=(self.delta_eps_learnable
                        if self.fair_mode == "E" else self.delta_eps),
            training=bool(self.training if training is None else training),
            use_sfs=self.use_sfs,
            use_phi=self.use_phi and self.fair_mode != "E",
            threshold_scope=self.threshold_scope,
            sfs_scope=self.sfs_scope,
        )
        return q_tilde, q_train, phi


class FairUnGSL(_SquareFairU):
    """Dense FairU-GSL refinement for small full-batch structures."""


class FairSparseUnGSL(_SquareFairU):
    """COO FairU-GSL refinement for sparse directed edge lists."""


class FairAnchorUnGSL(nn.Module):
    """FairU arithmetic for a node-anchor matrix R[N, num_anchors].

    Anchor layouts are an explicit engineering representation used by the
    scalable PROSE/IDGL adapters.  R[i, a] is the message from anchor node
    anchor_nodes[a] to recipient i.  The same recipient/sender formulas and
    SFS rule are applied; callers that need the paper's square S for a
    structure loss must first expand the anchor representation.
    """

    def __init__(self, n_nodes: int, entropy, sensitive, conf: Optional[dict], device):
        super().__init__()
        self.n_nodes = int(n_nodes)
        if self.n_nodes <= 0:
            raise ValueError("n_nodes must be positive")
        cfg = dict(conf or {})
        dev = torch.device(device)
        entropy = _as_vector(entropy, "entropy", self.n_nodes, dev)
        sensitive = _as_vector(sensitive, "sensitive", self.n_nodes, dev)
        _validate_inputs(entropy, sensitive)
        self.fair_mode = str(cfg.get("fair_mode", "default"))
        self.tau = float(cfg.get("tau", PAPER_TAU))
        self.Beta = float(cfg.get("beta", PAPER_BETA))
        self.beta = self.Beta
        self.delta_eps = float(cfg.get("delta_eps", PAPER_DELTA_EPS))
        _validate_hyperparameters(self.Beta, self.tau, self.delta_eps)
        self.threshold_scope = str(cfg.get("threshold_scope", "node"))
        if self.threshold_scope not in {"node", "group"}:
            raise ValueError("threshold_scope must be 'node' or 'group'")
        count = 2 if self.threshold_scope == "group" else self.n_nodes
        self.thresholds = nn.Parameter(torch.full(
            (count,), float(cfg.get("init_value", 0.5)), device=dev))
        if self.fair_mode == "E":
            delta_init = float(cfg.get("delta_eps_init", 0.0))
            if not math.isfinite(delta_init):
                raise ValueError("delta_eps_init must be finite")
            self.delta_eps_learnable = nn.Parameter(torch.full(
                (self.n_nodes,), delta_init, device=dev))
        else:
            self.lambdas = nn.Parameter(torch.full(
                (self.n_nodes,), float(cfg.get("lambda_init", 0.0)), device=dev))
        self.register_buffer("entropy", entropy)
        self.register_buffer("confidence_vector", torch.exp(-entropy))
        self.register_buffer("uncertainty_vector", 1.0 - torch.exp(-entropy))
        self.register_buffer("sensitive", sensitive)
        use_sfs = cfg.get("use_sfs", None)
        if use_sfs is None:
            use_sfs = cfg.get("use_fairdrop", True)
        self.use_sfs = bool(use_sfs)
        self.use_fairdrop = self.use_sfs
        self.sfs_scope = str(cfg.get("sfs_scope", "same"))
        if self.sfs_scope not in {"same", "all"}:
            raise ValueError("sfs_scope must be 'same' or 'all'")
        self.use_phi = bool(cfg.get("use_phi", True))
        self._phi_enabled = self.use_phi and self.fair_mode != "E"
        self.last_diagnostics: dict[str, torch.Tensor] = {}

    def _factors(self, adjacency, anchor_nodes, *, use_psi, use_phi, training):
        if not torch.is_tensor(adjacency) or adjacency.ndim != 2:
            raise TypeError("anchor adjacency must be a dense [N, R] tensor")
        if adjacency.shape[0] != self.n_nodes:
            raise ValueError("anchor adjacency has the wrong node count")
        if adjacency.is_complex() or not adjacency.is_floating_point():
            raise TypeError(
                "anchor adjacency must use a real floating-point dtype"
            )
        if adjacency.numel() and not torch.isfinite(adjacency).all():
            raise ValueError("anchor adjacency contains non-finite values")
        if adjacency.numel() and (adjacency < 0).any():
            raise ValueError("anchor adjacency must be non-negative")
        anchors = torch.as_tensor(
            anchor_nodes, dtype=torch.long, device=adjacency.device
        ).reshape(-1)
        if anchors.numel() != adjacency.shape[1] or anchors.numel() == 0:
            raise ValueError("anchor index count must equal adjacency columns")
        if torch.any(anchors < 0) or torch.any(anchors >= self.n_nodes):
            raise IndexError("anchor index is outside the node range")
        if torch.unique(anchors).numel() != anchors.numel():
            raise ValueError("anchor indices must be unique")
        if adjacency.device != self.sensitive.device:
            raise ValueError(
                "anchor adjacency and FairU buffers must be on the same device"
            )
        recipient_group = self.sensitive.view(-1, 1)
        sender_group = self.sensitive[anchors].view(1, -1)
        cross = (recipient_group - sender_group).abs()
        confidence = self.confidence_vector[anchors].view(1, -1)
        if self.threshold_scope == "node":
            threshold = self.thresholds.view(-1, 1)
        else:
            threshold = self.thresholds[self.sensitive.long()].view(-1, 1)
        delta_eps = (
            self.delta_eps_learnable.view(-1, 1)
            if self.fair_mode == "E"
            else self.delta_eps
        )
        argument = confidence - threshold + delta_eps * cross
        if use_psi:
            q_tilde = torch.where(
                argument >= 0,
                self.tau * torch.sigmoid(argument),
                adjacency.new_full(argument.shape, self.Beta),
            )
            floor = (argument < 0) & (adjacency != 0)
            if self.sfs_scope == "same":
                floor_to_sample = floor & (cross == 0)
            elif self.sfs_scope == "all":
                floor_to_sample = floor
            else:
                raise ValueError("sfs_scope must be 'same' or 'all'")
            if training and self.use_sfs:
                sample = torch.bernoulli(
                    adjacency.new_full(q_tilde.shape, self.Beta)
                )
                q_train = torch.where(floor_to_sample, sample, q_tilde)
            else:
                q_train = q_tilde
        else:
            q_tilde = q_train = torch.ones_like(adjacency)
        # Mode E replaces phi with its learnable threshold offset.
        use_phi = bool(use_phi) and self.fair_mode != "E"
        if use_phi:
            phi = (
                1.0 - torch.sigmoid(self.lambdas).view(-1, 1)
                * cross * (1.0 - confidence)
            )
        else:
            phi = torch.ones_like(adjacency)
        gate_floor = (argument < 0) & (adjacency != 0) if use_psi else torch.zeros_like(adjacency, dtype=torch.bool)
        gate_pass = (argument >= 0) & (adjacency != 0) if use_psi else adjacency != 0
        return adjacency * q_train * phi, q_tilde, q_train, phi, cross, anchors, gate_floor, gate_pass

    def _refine(self, adjacency, anchor_nodes, *, use_psi, use_phi, training):
        if training is None:
            training = bool(self.training)
        result, q_tilde, q_train, phi, cross, anchors, gate_floor, gate_pass = self._factors(
            adjacency, anchor_nodes, use_psi=use_psi, use_phi=use_phi,
            training=bool(training)
        )
        self.last_diagnostics = {
            "q_tilde": q_tilde,
            "q_train": q_train,
            "phi": phi,
            "cross": cross,
            "anchor_nodes": anchors,
            "gate_floor": gate_floor,
            "gate_pass": gate_pass,
            "represented_nonzero": adjacency != 0,
        }
        return result

    def forward(self, adjacency, anchor_nodes):
        return self._refine(
            adjacency, anchor_nodes, use_psi=True, use_phi=self.use_phi,
            training=None
        )

    def apply_psi_only(self, adjacency, anchor_nodes):
        return self._refine(
            adjacency, anchor_nodes, use_psi=True, use_phi=False, training=None
        )

    def apply_phi_only(self, adjacency, anchor_nodes):
        return self._refine(
            adjacency, anchor_nodes, use_psi=False, use_phi=self.use_phi,
            training=None
        )

    def ungsl_parameters(self):
        return [self.thresholds]

    def fairness_parameters(self):
        if self.fair_mode == "E":
            return [self.delta_eps_learnable]
        return [self.lambdas]


__all__ = [
    "FairUnGSL", "FairSparseUnGSL", "FairAnchorUnGSL",
    "PAPER_TAU", "PAPER_BETA", "PAPER_DELTA_EPS",
]
