"""
Standalone GCN implementation for FairUnGSL.
Does not depend on OpenGSL — can be used independently.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class GraphConvolution(nn.Module):
    """Simple GCN layer: Z = D^{-1/2} A D^{-1/2} X W"""

    def __init__(self, in_features, out_features, bias=True):
        super(GraphConvolution, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
        else:
            self.bias = None
        self.reset_parameters()

    def reset_parameters(self):
        stdv = 1. / math.sqrt(self.weight.size(1))
        self.weight.data.uniform_(-stdv, stdv)
        if self.bias is not None:
            self.bias.data.uniform_(-stdv, stdv)

    def forward(self, x, adj):
        support = torch.mm(x, self.weight)
        if adj.is_sparse:
            output = torch.spmm(adj, support)
        else:
            output = torch.mm(adj, support)
        if self.bias is not None:
            output = output + self.bias
        return output


class GCN(nn.Module):
    """
    Two-layer GCN for node classification.

    Parameters
    ----------
    n_feat : int
        Number of input features.
    n_hid : int
        Number of hidden units.
    n_class : int
        Number of output classes.
    dropout : float
        Dropout rate.
    """

    def __init__(self, n_feat, n_hid, n_class, dropout=0.5):
        super(GCN, self).__init__()
        self.gc1 = GraphConvolution(n_feat, n_hid)
        self.gc2 = GraphConvolution(n_hid, n_class)
        self.dropout = dropout

    def forward(self, x, adj, return_hidden=False):
        h = F.relu(self.gc1(x, adj))
        self._hidden = h  # Cache for adversarial debiasing (v5)
        h = F.dropout(h, self.dropout, training=self.training)
        out = self.gc2(h, adj)
        if return_hidden:
            return out, h
        return out


def _validate_square_adjacency(adj, *, strict_nonnegative=False):
    """Validate the tensor contract shared by dense and sparse normalizers."""
    if not isinstance(adj, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(adj)}")
    if adj.ndim != 2 or adj.shape[0] != adj.shape[1]:
        raise ValueError(
            "adjacency must be a square rank-2 tensor, "
            f"got shape {tuple(adj.shape)}"
        )
    if not adj.is_floating_point():
        raise TypeError("adjacency must use a floating-point dtype")
    if adj.is_sparse:
        # ``values()`` is only defined for a coalesced COO tensor.  Validation
        # must not mutate the caller's tensor, so inspect a coalesced view.
        values = adj.coalesce().values()
    else:
        values = adj
    if values.numel() and not torch.isfinite(values).all():
        raise ValueError("adjacency contains non-finite values")
    if strict_nonnegative and values.numel() and (values < 0).any():
        raise ValueError("paper normalization requires a non-negative adjacency")


def _identity_sparse(n, *, device, dtype):
    diagonal = torch.arange(n, device=device, dtype=torch.long)
    indices = diagonal.unsqueeze(0).expand(2, -1)
    values = torch.ones(n, device=device, dtype=dtype)
    return torch.sparse_coo_tensor(
        indices, values, (n, n), device=device, dtype=dtype
    ).coalesce()


def _add_self_loops_dense(adj):
    n = adj.shape[0]
    return adj + torch.eye(n, device=adj.device, dtype=adj.dtype)


def _add_self_loops_sparse(adj):
    """Add one identity matrix without densifying a COO adjacency."""
    adj = adj.coalesce()
    identity = _identity_sparse(
        adj.shape[0], device=adj.device, dtype=adj.dtype
    )
    # Concatenate and coalesce instead of relying on sparse ``add`` kernels;
    # the latter have differed in duplicate-index and autograd support across
    # PyTorch releases.
    return torch.sparse_coo_tensor(
        torch.cat((adj.indices(), identity.indices()), dim=1),
        torch.cat((adj.values(), identity.values()), dim=0),
        adj.shape,
        device=adj.device,
        dtype=adj.dtype,
    ).coalesce()


def _normalize_dense(adj, *, add_self_loops=False, strict_nonnegative=False):
    if not adj.is_floating_point():
        if adj.is_complex():
            raise TypeError("adjacency must use a real floating-point dtype")
        adj = adj.to(dtype=torch.get_default_dtype())
    _validate_square_adjacency(adj, strict_nonnegative=strict_nonnegative)
    if add_self_loops:
        adj = _add_self_loops_dense(adj)
    degree = adj.sum(dim=1)
    # The paper assumes a non-negative adjacency.  Zero-degree rows remain
    # zero instead of producing inf/nan in the inverse square root.
    d_inv_sqrt = torch.where(
        degree > 0,
        degree.clamp_min(torch.finfo(degree.dtype).tiny).rsqrt(),
        torch.zeros_like(degree),
    )
    return d_inv_sqrt.unsqueeze(1) * adj * d_inv_sqrt.unsqueeze(0)


def _normalize_sparse(adj, *, add_self_loops=False, strict_nonnegative=False):
    if not adj.is_floating_point():
        if adj.is_complex():
            raise TypeError("adjacency must use a real floating-point dtype")
        adj = adj.to(dtype=torch.get_default_dtype())
    _validate_square_adjacency(adj, strict_nonnegative=strict_nonnegative)
    adj = adj.coalesce()
    if add_self_loops:
        adj = _add_self_loops_sparse(adj)

    degree = torch.sparse.sum(adj, dim=1).to_dense()
    d_inv_sqrt = torch.where(
        degree > 0,
        degree.clamp_min(torch.finfo(degree.dtype).tiny).rsqrt(),
        torch.zeros_like(degree),
    )
    row, col = adj.indices()[0], adj.indices()[1]
    values = adj.values() * d_inv_sqrt[row] * d_inv_sqrt[col]
    return torch.sparse_coo_tensor(
        adj.indices(), values, adj.shape, device=adj.device, dtype=adj.dtype
    ).coalesce()


def normalize_adj(adj, *, add_self_loops=False):
    """Symmetrically normalize an adjacency.

    This compatibility helper computes ``D^-1/2 A D^-1/2`` and, by default,
    preserves the historical behavior of this artifact (no added identity).
    Set ``add_self_loops=True`` when the caller owns the paper's
    ``A + I`` step.  New paper-faithful code should generally call
    :func:`normalize_paper_adj`, which also validates non-negative weights.
    """
    if not isinstance(adj, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(adj)}")
    if adj.layout != torch.strided and adj.layout != torch.sparse_coo:
        try:
            adj = adj.to_sparse_coo()
        except (RuntimeError, AttributeError) as error:
            raise TypeError("adjacency must be dense or COO sparse") from error
    if adj.is_sparse:
        return _normalize_sparse(adj, add_self_loops=add_self_loops)
    return _normalize_dense(adj, add_self_loops=add_self_loops)


def normalize_adj_sparse(adj_sparse, *, add_self_loops=False):
    """Sparse compatibility wrapper for :func:`normalize_adj`."""
    if not isinstance(adj_sparse, torch.Tensor):
        raise TypeError("normalize_adj_sparse expects a sparse COO tensor")
    if adj_sparse.layout != torch.sparse_coo:
        try:
            adj_sparse = adj_sparse.to_sparse_coo()
        except (RuntimeError, AttributeError) as error:
            raise TypeError("normalize_adj_sparse expects a sparse COO tensor") from error
    return _normalize_sparse(adj_sparse, add_self_loops=add_self_loops)


def normalize_paper_adj(adj):
    """Apply the paper's ``D^-1/2 (A + I) D^-1/2`` normalization.

    The identity is added exactly once by this function.  If the input already
    contains diagonal entries, they are incremented by one, matching the
    equation rather than merely ensuring that a loop exists.  Dense input
    remains dense and sparse input remains sparse.
    """
    if not isinstance(adj, torch.Tensor):
        raise TypeError(f"Expected torch.Tensor, got {type(adj)}")
    if adj.layout != torch.strided and adj.layout != torch.sparse_coo:
        try:
            adj = adj.to_sparse_coo()
        except (RuntimeError, AttributeError) as error:
            raise TypeError("adjacency must be dense or COO sparse") from error
    if adj.is_sparse:
        return _normalize_sparse(
            adj, add_self_loops=True, strict_nonnegative=True
        )
    return _normalize_dense(
        adj, add_self_loops=True, strict_nonnegative=True
    )


def normalize_paper_adj_sparse(adj_sparse):
    """Sparse implementation of the paper's ``D^-1/2 (A + I) D^-1/2``."""
    if not isinstance(adj_sparse, torch.Tensor):
        raise TypeError("normalize_paper_adj_sparse expects a sparse COO tensor")
    if adj_sparse.layout != torch.sparse_coo:
        try:
            adj_sparse = adj_sparse.to_sparse_coo()
        except (RuntimeError, AttributeError) as error:
            raise TypeError("normalize_paper_adj_sparse expects a sparse COO tensor") from error
    return _normalize_sparse(
        adj_sparse, add_self_loops=True, strict_nonnegative=True
    )


__all__ = [
    "GraphConvolution",
    "GCN",
    "normalize_adj",
    "normalize_adj_sparse",
    "normalize_paper_adj",
    "normalize_paper_adj_sparse",
]
