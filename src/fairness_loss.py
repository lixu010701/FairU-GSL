"""FairU-GSL training objective from Eqs. (17)--(19).

The structural term is the squared Frobenius distance between the training
refined adjacency and the observed adjacency.  It is intentionally separate
from group-connectivity diagnostics: the latter may be useful for analysis but
is not the method's objective.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _positive_probability(logits: torch.Tensor) -> torch.Tensor:
    if logits.ndim == 1:
        return torch.sigmoid(logits)
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError("logits must be [N] or [N,C] with C>=2")
    return F.softmax(logits, dim=1)[:, 1]


def _node_vector(value, name: str, n_nodes: int, device: torch.device,
                 *, dtype=None) -> torch.Tensor:
    """Move a node-level input to the logits device and validate its length."""
    result = torch.as_tensor(value, device=device)
    if dtype is not None:
        result = result.to(dtype=dtype)
    result = result.reshape(-1)
    if result.numel() != n_nodes:
        raise ValueError(
            f"{name} must contain one value per logit row ({n_nodes}), "
            f"got {result.numel()}"
        )
    return result


def _coo_from_value(value, name: str):
    """Return ``(tensor, is_sparse)`` for a dense tensor or COO tuple.

    A tuple is the public representation used by sparse backbone adapters.  We
    validate it here instead of relying on ``torch.sparse_coo_tensor`` to emit
    a late or device-dependent error.  ``values`` is kept as the original
    tensor whenever possible, so gradients to a learned sparse structure are
    preserved.
    """
    if isinstance(value, tuple):
        if len(value) != 3:
            raise ValueError(f"{name} COO tuple must be (indices, values, shape)")
        indices, values, shape = value
        if not torch.is_tensor(indices) or not torch.is_tensor(values):
            raise TypeError(f"{name} COO indices and values must be tensors")
        if indices.ndim != 2 or indices.shape[0] != 2:
            raise ValueError(f"{name} COO indices must have shape [2, E]")
        if values.ndim != 1 or values.numel() != indices.shape[1]:
            raise ValueError(f"{name} COO values must have shape [E]")
        try:
            shape = tuple(int(item) for item in shape)
        except (TypeError, ValueError) as error:
            raise ValueError(f"{name} COO shape is invalid") from error
        if len(shape) != 2 or any(item < 0 for item in shape):
            raise ValueError(f"{name} COO shape must contain two non-negative dimensions")
        tensor = torch.sparse_coo_tensor(
            indices.to(device=values.device, dtype=torch.long),
            values,
            shape,
            device=values.device,
            dtype=values.dtype,
        ).coalesce()
        return tensor, True

    if not torch.is_tensor(value):
        raise TypeError(f"{name} adjacency must be a tensor or COO tuple")
    if value.layout == torch.sparse_coo:
        return value.coalesce(), True
    if value.layout != torch.strided:
        # Compressed sparse layouts have subtly different indexing and are not
        # part of the artifact's sparse contract.  Convert explicitly so the
        # formula below still has one well-defined representation.
        try:
            return value.to_sparse_coo().coalesce(), True
        except (RuntimeError, AttributeError) as error:
            raise TypeError(f"{name} adjacency must be dense or COO sparse") from error
    if value.ndim != 2:
        raise ValueError(f"{name} dense adjacency must have rank 2")
    return value, False


def _prepare_adjacency(value, name: str):
    """Validate and normalize dtype/layout for a structure-loss operand."""
    value, is_sparse = _coo_from_value(value, name)
    if value.is_complex():
        raise TypeError(f"{name} adjacency must use a real dtype")
    if not value.is_floating_point():
        value = value.to(dtype=torch.get_default_dtype())
    values = value.values() if is_sparse else value
    if values.numel() and not torch.isfinite(values).all():
        raise ValueError(f"{name} adjacency contains non-finite values")
    if is_sparse:
        rows, cols = value.indices()[0], value.indices()[1]
        if rows.numel() and (
            int(rows.min()) < 0
            or int(cols.min()) < 0
            or int(rows.max()) >= value.shape[0]
            or int(cols.max()) >= value.shape[1]
        ):
            raise IndexError(f"{name} COO index is outside the adjacency shape")
    return value, is_sparse


def _squared_frobenius(refined, observed) -> torch.Tensor:
    """Compute the exact ``||refined - observed||_F^2``.

    Sparse operands are combined by a coordinate union rather than subtracting
    two COO tensors directly.  This matters when the tensors have disjoint
    support: a sparse subtraction implementation may retain only matching
    entries or reject the operation on some PyTorch versions.  For a dense and
    a sparse operand we use the equivalent cross-term identity, avoiding an
    ``N x N`` densification while retaining gradients to both operands.
    """
    if refined is None or observed is None:
        raise ValueError("both refined and observed adjacency are required")
    refined, refined_sparse = _prepare_adjacency(refined, "refined")
    observed, observed_sparse = _prepare_adjacency(observed, "observed")
    if refined.shape != observed.shape:
        raise ValueError(
            "adjacency shapes differ: "
            f"{tuple(refined.shape)} vs {tuple(observed.shape)}"
        )
    if refined.device != observed.device:
        raise ValueError(
            "adjacency tensors must be on the same device: "
            f"{refined.device} vs {observed.device}"
        )

    dtype = torch.promote_types(refined.dtype, observed.dtype)
    if refined.dtype != dtype:
        refined = refined.to(dtype=dtype)
    if observed.dtype != dtype:
        observed = observed.to(dtype=dtype)

    if refined_sparse and observed_sparse:
        # Concatenating signed values and coalescing computes the sum at every
        # coordinate, including coordinates present in only one operand.
        indices = torch.cat((refined.indices(), observed.indices()), dim=1)
        values = torch.cat((refined.values(), -observed.values()), dim=0)
        diff = torch.sparse_coo_tensor(
            indices, values, refined.shape,
            device=refined.device, dtype=dtype,
        ).coalesce()
        return diff.values().square().sum()

    if refined_sparse:
        sparse = refined
        dense = observed
        rows, cols = sparse.indices()[0], sparse.indices()[1]
        sparse_values = sparse.values()
        dense_at_sparse = dense[rows, cols]
        return (
            dense.square().sum()
            - 2.0 * (sparse_values * dense_at_sparse).sum()
            + sparse_values.square().sum()
        )

    if observed_sparse:
        sparse = observed
        dense = refined
        rows, cols = sparse.indices()[0], sparse.indices()[1]
        sparse_values = sparse.values()
        dense_at_sparse = dense[rows, cols]
        return (
            dense.square().sum()
            - 2.0 * (sparse_values * dense_at_sparse).sum()
            + sparse_values.square().sum()
        )

    return (refined - observed).square().sum()


class FairnessLoss(nn.Module):
    """Composite paper objective with sigmoid fairness curriculum.

    Parameters are named after the paper.  ``warmup_epochs`` remains accepted
    for old configuration files; when supplied without ``total_epochs`` it is
    converted to a midpoint/steepness schedule rather than a linear ramp.
    """

    def __init__(self, alpha_sp: float = 1.0, alpha_struct: float = 1.0,
                 alpha_max: float = 1.0, warmup_epochs: Optional[int] = None,
                 alpha_eo: float = 1.0, *, total_epochs: Optional[int] = None,
                 curriculum_kappa: float = 10.0,
                 curriculum_t0: float = 0.5,
                 paper_epoch_indexing: bool = False):
        super().__init__()
        self.alpha_sp = float(alpha_sp)
        self.alpha_eo = float(alpha_eo)
        self.alpha_struct = float(alpha_struct)
        self.alpha_max = float(alpha_max)
        self.total_epochs = int(total_epochs or 0)
        self.curriculum_kappa = float(curriculum_kappa)
        self.curriculum_t0 = float(curriculum_t0)
        self.warmup_epochs = warmup_epochs
        # ``train.py`` iterates with a zero-based counter.  The manuscript's
        # Algorithm 1 labels epochs 1..T, so strict callers can opt into the
        # one-step offset without breaking legacy result records.
        if not isinstance(paper_epoch_indexing, bool):
            raise TypeError("paper_epoch_indexing must be a boolean")
        self.paper_epoch_indexing = paper_epoch_indexing
        if any(not math.isfinite(value) for value in (
            self.alpha_max, self.alpha_sp, self.alpha_eo, self.alpha_struct,
            self.curriculum_kappa, self.curriculum_t0,
        )):
            raise ValueError("fairness loss parameters must be finite")
        if self.alpha_max < 0 or self.alpha_sp < 0 or self.alpha_eo < 0 \
                or self.alpha_struct < 0:
            raise ValueError("fairness loss weights must be non-negative")
        if self.curriculum_kappa <= 0:
            raise ValueError("curriculum_kappa must be positive")
        if not 0.0 <= self.curriculum_t0 <= 1.0:
            raise ValueError("curriculum_t0 must be in [0, 1]")

    def get_alpha(self, epoch: int, total_epochs: Optional[int] = None,
                  *, paper_epoch_indexing: Optional[bool] = None) -> float:
        """Return Eq. (19): ``alpha_max * sigmoid(kappa*(t/T-t0))``.

        ``epoch`` is interpreted as a zero-based loop index by default.  Set
        ``paper_epoch_indexing=True`` (or pass it to the constructor) to map
        loop index ``0..T-1`` to the manuscript's ``t=1..T`` labels.
        """
        total = int(total_epochs or self.total_epochs or self.warmup_epochs or 0)
        if total <= 0:
            raise ValueError("total_epochs must be a positive integer")
        if isinstance(epoch, bool) or not isinstance(epoch, int):
            raise TypeError("epoch must be an integer")
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        use_paper_indexing = (
            self.paper_epoch_indexing
            if paper_epoch_indexing is None else paper_epoch_indexing
        )
        if not isinstance(use_paper_indexing, bool):
            raise TypeError("paper_epoch_indexing must be a boolean")
        step = epoch + 1 if use_paper_indexing else epoch
        progress = float(step) / total
        return self.alpha_max * torch.sigmoid(torch.tensor(
            self.curriculum_kappa * (progress - self.curriculum_t0),
            dtype=torch.float32)).item()

    def compute_sp_loss(self, logits: torch.Tensor, sensitive: torch.Tensor,
                        mask: torch.Tensor) -> torch.Tensor:
        """Differentiable absolute statistical-parity violation."""
        p = _positive_probability(logits)
        n_nodes = p.shape[0]
        s = _node_vector(sensitive, "sensitive", n_nodes, p.device)
        m = _node_vector(mask, "mask", n_nodes, p.device, dtype=torch.bool)
        g0, g1 = m & (s == 0), m & (s == 1)
        if not bool(g0.any()) or not bool(g1.any()):
            return p.new_zeros(())
        return (p[g0].mean() - p[g1].mean()).abs()

    def compute_eo_loss(self, logits: torch.Tensor, sensitive: torch.Tensor,
                        labels: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Differentiable absolute true-positive-rate gap."""
        p = _positive_probability(logits)
        n_nodes = p.shape[0]
        s = _node_vector(sensitive, "sensitive", n_nodes, p.device)
        y = _node_vector(labels, "labels", n_nodes, p.device)
        m = _node_vector(mask, "mask", n_nodes, p.device, dtype=torch.bool) & (y == 1)
        g0, g1 = m & (s == 0), m & (s == 1)
        # The paper skips EO when either positive-class group is absent.
        if not bool(g0.any()) or not bool(g1.any()):
            return p.new_zeros(())
        return (p[g0].mean() - p[g1].mean()).abs()

    def compute_structure_loss(self, refined, observed=None,
                               sensitive=None) -> torch.Tensor:
        """Return the paper's squared Frobenius structure-preservation term.

        ``sensitive`` is accepted as a deprecated third positional argument so
        old callers fail gracefully with a clear message instead of silently
        optimizing a different group-balance objective.
        """
        if observed is None:
            raise ValueError(
                "paper FairU-GSL structure loss requires the observed adjacency "
                "as the second argument"
            )
        return _squared_frobenius(refined, observed)

    def forward(self, logits: torch.Tensor, refined_adj, sensitive: torch.Tensor,
                mask: torch.Tensor, epoch: int, labels: Optional[torch.Tensor] = None,
                observed_adj=None, total_epochs: Optional[int] = None) -> torch.Tensor:
        """Compute ``L_task``'s fairness component (without cross entropy).

        ``train.py`` computes cross entropy separately and adds this result.
        ``observed_adj`` is mandatory when ``alpha_struct > 0``.
        """
        sp = self.compute_sp_loss(logits, sensitive, mask)
        if labels is None or self.alpha_eo <= 0:
            eo = logits.new_zeros(())
        else:
            eo = self.compute_eo_loss(logits, sensitive, labels, mask)
        if self.alpha_struct > 0:
            struct = self.compute_structure_loss(refined_adj, observed_adj)
        else:
            struct = logits.new_zeros(())
        alpha = self.get_alpha(epoch, total_epochs)
        return logits.new_tensor(alpha) * (
            self.alpha_sp * sp + self.alpha_eo * eo + self.alpha_struct * struct
        )


__all__ = ["FairnessLoss"]
