"""
FairIDGL: IDGL + FairUnGSL integration.

IDGL (Iterative Deep Graph Learning) learns graph structure via weighted cosine
similarity with iterative refinement: it first learns from raw features, then
refines using GCN hidden representations until convergence.

Two modes:
- Normal mode (small graphs, <=3000 nodes): full [N, N] adjacency + FairUnGSL dense
- Scalable mode (large graphs, >3000 nodes): [N, anchor_num] + FairAnchorUnGSL
"""

import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_BACKBONE_DIR = os.path.dirname(__file__)
if _BACKBONE_DIR not in sys.path:
    sys.path.insert(0, _BACKBONE_DIR)

from gcn import GCN, normalize_adj, normalize_paper_adj, normalize_paper_adj_sparse
from FairUnGSLmodule import FairUnGSL, FairSparseUnGSL

# Import FairAnchorUnGSL from PROSE backbone
_PROSE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'PROSE'))
if _PROSE_DIR not in sys.path:
    sys.path.insert(0, _PROSE_DIR)
from fair_prose import FairAnchorUnGSL, compute_anchor_adj

from idgl_utils import (IDGLGraphLearner, compute_graph_regularization,
                        diff, sample_anchors)


class AnchorGCNLayer(nn.Module):
    """GCN layer supporting anchor-based message passing for scalable IDGL."""

    def __init__(self, in_features, out_features, bias=False):
        super().__init__()
        self.weight = nn.Parameter(torch.FloatTensor(in_features, out_features))
        nn.init.xavier_uniform_(self.weight)
        if bias:
            self.bias = nn.Parameter(torch.FloatTensor(out_features))
            nn.init.zeros_(self.bias)
        else:
            self.bias = None

    def forward(self, x, adj, anchor_mp=False):
        support = torch.mm(x, self.weight)
        if anchor_mp:
            # Node-anchor-node message passing
            node_norm = adj / torch.clamp(adj.sum(dim=-2, keepdim=True), min=1e-12)
            anchor_norm = adj / torch.clamp(adj.sum(dim=-1, keepdim=True), min=1e-12)
            output = torch.matmul(anchor_norm, torch.matmul(node_norm.transpose(-1, -2), support))
        else:
            if adj.is_sparse:
                output = torch.spmm(adj, support)
            else:
                output = torch.mm(adj, support)
        if self.bias is not None:
            output = output + self.bias
        return output


class ScalableGCN(nn.Module):
    """GCN with anchor message passing + skip connection for scalable IDGL."""

    def __init__(self, n_feat, n_hid, n_class, dropout=0.5):
        super().__init__()
        self.layer1 = AnchorGCNLayer(n_feat, n_hid)
        self.layer2 = AnchorGCNLayer(n_hid, n_class)
        self.dropout = dropout

    def forward(self, x, init_adj, cur_anchor_adj, graph_skip_conn,
                first=True, first_agg=None, update_ratio=None, first_anchor_adj=None,
                paper_square=False):
        """Forward with anchor MP or an explicitly normalized square operator.

        Returns: (first_agg, node_vec, output)
        """
        anchor_mp = not paper_square
        # Layer 1
        anchor_out = self.layer1(x, cur_anchor_adj, anchor_mp=anchor_mp)
        if not first and update_ratio is not None and first_anchor_adj is not None:
            first_anchor_out = self.layer1(x, first_anchor_adj, anchor_mp=anchor_mp)
            anchor_out = update_ratio * anchor_out + (1 - update_ratio) * first_anchor_out

        if first:
            # Strict FairU runs set graph_skip_conn=0, so the observed graph
            # is not a predictor view.  Avoid materializing its aggregation in
            # that branch (important for sparse/large IDGL runs).
            if graph_skip_conn == 0:
                first_agg = torch.zeros_like(anchor_out)
            else:
                first_agg = self.layer1(x, init_adj, anchor_mp=False)

        h = (1 - graph_skip_conn) * anchor_out + graph_skip_conn * first_agg
        h = F.relu(h)
        h = F.dropout(h, self.dropout, training=self.training)
        node_vec = h

        # Layer 2
        anchor_out2 = self.layer2(h, cur_anchor_adj, anchor_mp=anchor_mp)
        if not first and update_ratio is not None and first_anchor_adj is not None:
            first_anchor_out2 = self.layer2(h, first_anchor_adj, anchor_mp=anchor_mp)
            anchor_out2 = update_ratio * anchor_out2 + (1 - update_ratio) * first_anchor_out2

        if graph_skip_conn == 0:
            output = anchor_out2
        else:
            orig_out2 = self.layer2(h, init_adj, anchor_mp=False)
            output = (1 - graph_skip_conn) * anchor_out2 + graph_skip_conn * orig_out2

        return first_agg, node_vec, output


class FairIDGL(nn.Module):
    """IDGL + FairUnGSL for fair graph structure learning.

    Normal mode: full [N, N] graph learning + FairUnGSL dense
    Scalable mode: [N, anchor_num] + FairAnchorUnGSL
    """

    def __init__(self, n_nodes, n_feat, n_class, entropy, sensitive, conf, device='cuda:0'):
        super().__init__()

        self.n_nodes = n_nodes
        self.n_class = n_class
        self.device = device
        self.paper_strict = bool(conf.get('paper_strict', False))
        self.paper_square_max_nodes = int(conf.get('paper_square_max_nodes', 5000))

        n_hidden = conf.get('n_hidden', 64)
        dropout = conf.get('dropout', 0.5)

        # Fair modes: default applies psi and phi together; D applies psi per
        # iteration and phi to the final graph; G uses only the loss-driven IGFR.
        self.fair_mode = conf.get('fair_mode', 'default')

        # v5: hidden representation debiasing inside iteration loop
        self.debias_hidden_alpha = conf.get('debias_hidden_alpha', 0.0)  # 0 = disabled

        # v6 Mode G: graph fairness regularization weight
        self.graph_fair_weight = conf.get('graph_fair_weight', 0.0)

        # Store sensitive attribute (needed for debias_hidden and graph fair loss)
        if self.debias_hidden_alpha > 0 or self.graph_fair_weight > 0 or self.fair_mode == 'G':
            self.register_buffer('_sensitive', sensitive.float().to(device))

        # IDGL hyperparameters
        self.graph_skip_conn = conf.get('graph_skip_conn', 0.8)
        self.update_adj_ratio = conf.get('update_adj_ratio', 0.1)
        self.max_iter = conf.get('max_iter', 10)
        self.eps_adj = conf.get('eps_adj', 4e-5)
        self.feat_adj_dropout = conf.get('feat_adj_dropout', 0.5)
        self.smoothness_ratio = conf.get('smoothness_ratio', 0.2)
        self.degree_ratio = conf.get('degree_ratio', 0.0)
        self.sparsity_ratio = conf.get('sparsity_ratio', 0.0)

        # Scalable mode
        self.scalable_run = conf.get('scalable_run', n_nodes > 3000)
        self.num_anchors = conf.get('num_anchors', min(700, n_nodes // 2))
        if self.paper_strict and self.scalable_run \
                and self.n_nodes > self.paper_square_max_nodes:
            raise ValueError(
                f"IDGL paper_strict scalable mode requires the exact square S "
                f"induced by its anchor operator; n_nodes={self.n_nodes} exceeds "
                f"paper_square_max_nodes={self.paper_square_max_nodes}. The "
                f"rectangular FairU shortcut is not the paper operator. Provide "
                f"enough memory and raise the limit deliberately, or use a "
                f"clearly labelled non-strict anchor approximation."
            )

        # Graph Learners
        num_pers = conf.get('graph_learn_num_pers', 4)
        epsilon = conf.get('graph_learn_epsilon', None)
        epsilon2 = conf.get('graph_learn_epsilon2', None)
        topk = conf.get('graph_learn_topk', None)
        topk2 = conf.get('graph_learn_topk2', None)

        self.graph_learner = IDGLGraphLearner(n_feat, topk=topk, epsilon=epsilon, num_pers=num_pers)
        self.graph_learner2 = IDGLGraphLearner(n_hidden, topk=topk2, epsilon=epsilon2, num_pers=num_pers)

        # Classifier
        if self.scalable_run:
            print(f"  IDGL scalable mode (n_nodes={n_nodes}, anchors={self.num_anchors})")
            self.classifier = ScalableGCN(n_feat, n_hidden, n_class, dropout)
        else:
            print(f"  IDGL normal mode (n_nodes={n_nodes})")
            self.classifier = GCN(n_feat, n_hidden, n_class, dropout)

        # FairUnGSL module
        fair_conf = {
            'init_value': conf.get('init_value', 0.5),
            'beta': conf.get('beta', 0.1),
            'tau': conf.get('tau', 2.0),
            'lambda_init': conf.get('lambda_init', 0.0),
            'delta_eps': conf.get('delta_eps', 0.2),
            'use_fairdrop': conf.get('use_fairdrop', True),
            'use_sfs': conf.get('use_sfs', conf.get('use_fairdrop', True)),
            'use_phi': conf.get('use_phi', True),
            'fair_mode': self.fair_mode,
            'delta_eps_init': conf.get('delta_eps_init', 0.0),
            'threshold_scope': conf.get('threshold_scope', 'node'),
            'sfs_scope': conf.get('sfs_scope', 'same'),
        }

        if self.scalable_run and not self.paper_strict:
            self.fair_ungsl = FairAnchorUnGSL(n_nodes, entropy, sensitive, fair_conf, device)
        else:
            # Strict scalable IDGL expands its native anchor operator to the
            # exact induced N x N S before applying the paper's square FairU.
            self.fair_ungsl = FairUnGSL(n_nodes, entropy, sensitive, fair_conf, device)

        self._adj_norm_cache = None
        self._iter_loss_cache = torch.tensor(0.0)
        self._graph_fair_loss_cache = torch.tensor(0.0)
        # Per UnGSL's README: sample anchors only in first forward, reuse in subsequent epochs.
        self._fixed_anchor_idx = None
        # Keep anchor column semantics in the checkpoint.  A value of -1 means
        # that no scalable forward has sampled the IDs yet; exporters then
        # require an explicit anchor artifact instead of guessing.
        self.register_buffer(
            '_fixed_anchor_idx_state',
            torch.full(
                (self.num_anchors,) if self.scalable_run else (0,),
                -1, dtype=torch.long,
            ),
            persistent=True,
        )
        self._freeze_structure = bool(conf.get('freeze_backbone', False))
        # The manuscript's predictor is f_theta(X, N(B)) with no observed-graph
        # fusion after FairU.  Keep the historical IDGL skip path available for
        # legacy runs, but make the paper contract explicit and testable.
        self._unfrozen_max_iter = self.max_iter
        self._stage = 'fairu'
        self._fairu_enabled = True
        self._last_backbone_structure = None

    def set_stage(self, stage):
        """Select raw IDGL pretraining or FairU refinement."""
        stage = str(stage).lower()
        if stage not in {'backbone', 'fairu'}:
            raise ValueError("stage must be 'backbone' or 'fairu'")
        self._stage = stage
        self._fairu_enabled = stage == 'fairu'

    def _row_normalize(self, adj):
        return adj / torch.clamp(adj.sum(dim=-1, keepdim=True), min=1e-12)

    @staticmethod
    def _paper_normalize(adj):
        """Return the manuscript operator N(B), preserving sparse layout."""
        if adj.is_sparse:
            return normalize_paper_adj_sparse(adj)
        return normalize_paper_adj(adj)

    @staticmethod
    def _select_anchor_columns(adj, anchor_idx):
        """Extract ``A[:, anchor_idx]`` without densifying a sparse graph."""
        anchor_idx = torch.as_tensor(
            anchor_idx, dtype=torch.long, device=adj.device
        ).reshape(-1)
        if not adj.is_sparse:
            return adj.index_select(1, anchor_idx)
        coalesced = adj.coalesce()
        n_nodes = int(adj.shape[0])
        n_anchor = int(anchor_idx.numel())
        # Map global column ids to their compact anchor-column positions.
        position = torch.full(
            (n_nodes,), -1, dtype=torch.long, device=adj.device
        )
        position[anchor_idx] = torch.arange(
            n_anchor, dtype=torch.long, device=adj.device
        )
        rows, cols = coalesced.indices()
        compact_cols = position[cols]
        keep = compact_cols >= 0
        result = torch.zeros(
            (n_nodes, n_anchor), dtype=coalesced.dtype, device=adj.device
        )
        if bool(keep.any()):
            result.index_put_(
                (rows[keep], compact_cols[keep]),
                coalesced.values()[keep],
                accumulate=True,
            )
        return result

    def _dense_prediction_adj(self, adj_fair):
        """Build the adjacency consumed by the dense IDGL classifier.

        Strict runs use exactly N(A_hat) from the paper.  The legacy branch
        retains IDGL's native row-normalization and observed-graph skip blend.
        """
        if self.paper_strict:
            return self._paper_normalize(adj_fair)
        adj_norm = self._row_normalize(adj_fair)
        adj_fused = ((1 - self.graph_skip_conn) * adj_norm
                     + self.graph_skip_conn * self._adj_norm_cache)
        return F.dropout(adj_fused, self.feat_adj_dropout, training=self.training)

    def _debias_hidden(self, h):
        """Remove sensitive attribute direction from hidden representations.

        This ensures graph_learner2 sees fairer representations,
        producing a less biased graph without multiplicative accumulation.
        """
        if self.debias_hidden_alpha <= 0:
            return h
        s = self._sensitive
        h_0 = h[s == 0].mean(dim=0)
        h_1 = h[s == 1].mean(dim=0)
        direction = h_1 - h_0
        direction = direction / direction.norm().clamp(min=1e-8)
        proj = (h @ direction).unsqueeze(1) * direction.unsqueeze(0)
        return h - self.debias_hidden_alpha * proj

    def _compute_graph_fair_loss(self, adj, anchor_idx=None):
        """Compute graph-level fairness: |avg_same_edge - avg_cross_edge|.

        Directly regularizes the adjacency matrix to have balanced connectivity
        across sensitive groups. Gradient flows back to graph_learner parameters.
        """
        s = self._sensitive

        if anchor_idx is not None:
            # Anchor mode: adj is [N, S], compare node-anchor pairs
            s_anchor = s[anchor_idx]  # [S]
            same = (s.unsqueeze(1) == s_anchor.unsqueeze(0)).float()  # [N, S]
        else:
            # Dense mode: adj is [N, N]
            same = (s.unsqueeze(0) == s.unsqueeze(1)).float()  # [N, N]

        cross = 1.0 - same
        edge_mask = (adj > 0).float()

        n_same = (same * edge_mask).sum().clamp(min=1)
        n_cross = (cross * edge_mask).sum().clamp(min=1)
        avg_same = (adj * same * edge_mask).sum() / n_same
        avg_cross = (adj * cross * edge_mask).sum() / n_cross

        return (avg_same - avg_cross).abs()

    def forward(self, x, adj):
        if self.scalable_run:
            if self.paper_strict:
                return self._scalable_paper_square_forward(x, adj)
            return self._scalable_forward(x, adj)
        return self._normal_forward(x, adj)

    def _normal_forward(self, x, adj):
        """Full [N, N] mode for small graphs.

        fair_mode == "default": apply psi and phi at each iteration.
        fair_mode == "D": apply psi per iteration and phi once to the final graph.
        fair_mode == "F": run psi-only iterations, then detach and apply psi and
                          phi before GCN classification.
        fair_mode == "G": do not modify the graph with psi or phi. Use per-iteration
                           graph regularization loss (IGFR). Graph learner receives
                           direct gradient signal to produce fair graphs.
        """
        self._structure_reference = adj
        if self._adj_norm_cache is None:
            with torch.no_grad():
                # The strict protocol uses the same N(A) operator for the
                # observed-graph skip/initial aggregation as for every refined
                # graph.  The historical row-normalized compatibility path is
                # retained only for explicitly non-strict runs.
                self._adj_norm_cache = (
                    self._paper_normalize(adj)
                    if self.paper_strict else normalize_adj(adj)
                ).detach()

        if self._freeze_structure:
            self.graph_learner.eval()
            self.graph_learner2.eval()
        x_drop = x if self._freeze_structure else F.dropout(
            x, self.feat_adj_dropout, training=self.training)

        # Mode G leaves the learned graph unchanged. Modes D/F apply only
        # confidence filtering during iterative refinement; the default mode
        # applies the complete FairU-GSL transformation at every iteration.
        if not self._fairu_enabled:
            _apply = lambda a: a
        elif self.fair_mode == 'G':
            _apply = lambda a: a
        elif self.fair_mode in ('D', 'F'):
            _apply = self.fair_ungsl.apply_psi_only
        else:
            _apply = self.fair_ungsl

        # Iteration 1: learn from features
        if self._freeze_structure and getattr(self, '_frozen_structure_cache', None) is not None:
            raw_adj = self._frozen_structure_cache
        else:
            raw_adj = torch.clamp(self.graph_learner(x_drop), min=0)
            if self._freeze_structure:
                self._frozen_structure_cache = raw_adj.detach()
        adj_fair = _apply(raw_adj)
        adj_fused = self._dense_prediction_adj(adj_fair)

        output = self.classifier(x, adj_fused)
        node_vec = self.classifier.gc1(x, adj_fused)
        node_vec = F.relu(node_vec)

        iter_loss = compute_graph_regularization(
            raw_adj, x, self.smoothness_ratio, self.degree_ratio, self.sparsity_ratio)

        # Per-iteration graph fairness loss (works with any mode)
        graph_fair_loss = torch.tensor(0.0, device=x.device)
        if self.graph_fair_weight > 0:
            graph_fair_loss = self._compute_graph_fair_loss(raw_adj)

        first_adj_fair = adj_fair
        pre_adj = adj_fair
        n_iters = 1

        for i in range(self.max_iter - 1):
            # v5: debias hidden before feeding to graph_learner2
            node_vec_input = self._debias_hidden(node_vec.detach())
            raw_adj_new = torch.clamp(self.graph_learner2(node_vec_input), min=0)

            # Accumulate graph fairness loss before psi/phi modification.
            if self.graph_fair_weight > 0:
                graph_fair_loss = graph_fair_loss + self._compute_graph_fair_loss(raw_adj_new)

            adj_fair_new = _apply(raw_adj_new)
            adj_blend = self.update_adj_ratio * adj_fair_new + (1 - self.update_adj_ratio) * first_adj_fair
            adj_fused_new = self._dense_prediction_adj(adj_blend)

            output = self.classifier(x, adj_fused_new)
            node_vec = self.classifier.gc1(x, adj_fused_new)
            node_vec = F.relu(node_vec)

            iter_loss = iter_loss + compute_graph_regularization(
                raw_adj_new, x, self.smoothness_ratio, self.degree_ratio, self.sparsity_ratio)
            n_iters += 1

            if not self.training or diff(adj_fair_new, pre_adj, raw_adj) < self.eps_adj:
                break
            pre_adj = adj_fair_new

        self._iter_loss_cache = iter_loss / n_iters
        self._graph_fair_loss_cache = graph_fair_loss / n_iters if self.graph_fair_weight > 0 else torch.tensor(0.0, device=x.device)
        last_adj = adj_blend if self.max_iter > 1 else adj_fair
        self._last_backbone_structure = last_adj

        if self._fairu_enabled and self.fair_mode == 'F':
            last_adj_fair = self.fair_ungsl(last_adj.detach())
            adj_fused_fair = self._dense_prediction_adj(last_adj_fair)
            self._output_fair_cache = self.classifier(x, adj_fused_fair)
            return output, last_adj_fair, last_adj_fair
        elif self._fairu_enabled and self.fair_mode == 'D':
            last_adj_fair = self.fair_ungsl.apply_phi_only(last_adj)
            adj_fused_fair = self._dense_prediction_adj(last_adj_fair)
            output = self.classifier(x, adj_fused_fair)
            return output, last_adj_fair, last_adj_fair

        return output, last_adj, last_adj

    def _scalable_paper_square_forward(self, x, adj):
        """Exact square FairU path for IDGL's native anchor-induced operator.

        IDGL anchor message passing uses
        ``row_normalize(R) @ column_normalize(R).T @ (XW)``.  That induced
        square matrix is the backbone S in the paper.  It must be materialized
        before FairU; applying FairU to R and then multiplying is not equivalent.
        """
        self._structure_reference = adj

        def classify(structure):
            normalized = self._paper_normalize(structure)
            _, node_vec, output = self.classifier(
                x, None, normalized, 0.0, first=True, paper_square=True
            )
            return node_vec, output

        if self._freeze_structure and getattr(
                self, '_frozen_structure_cache', None) is not None:
            raw_square = self._frozen_structure_cache
            self._last_backbone_structure = raw_square
            refined = (
                self.fair_ungsl(raw_square)
                if self._fairu_enabled else raw_square
            )
            _, output = classify(refined)
            return output, refined, refined

        if self._freeze_structure:
            self.graph_learner.eval()
            self.graph_learner2.eval()
        x_drop = x if self._freeze_structure else F.dropout(
            x, self.feat_adj_dropout, training=self.training
        )

        # Anchor columns parameterize IDGL's learner; they are not the columns
        # of the FairU matrix.  Keep their global IDs fixed exactly as in the
        # native scalable implementation.
        if self._fixed_anchor_idx is None:
            state_ids = self._fixed_anchor_idx_state.to(x_drop.device)
            if (
                state_ids.numel() == self.num_anchors
                and bool((state_ids >= 0).all())
                and bool((state_ids < x_drop.size(0)).all())
                and torch.unique(state_ids).numel() == state_ids.numel()
            ):
                self._fixed_anchor_idx = state_ids.clone()
            else:
                _, self._fixed_anchor_idx = sample_anchors(
                    x_drop, self.num_anchors
                )
                self._fixed_anchor_idx_state.copy_(
                    self._fixed_anchor_idx.detach()
                )
        anchor_idx = self._fixed_anchor_idx
        anchor_feats = x_drop[anchor_idx]

        first_r = torch.clamp(
            self.graph_learner(x_drop, anchor=anchor_feats), min=0
        )
        first_square = compute_anchor_adj(first_r)
        last_square = first_square
        node_vec, output = classify(first_square)
        pre_square = first_square
        n_iters = 1
        # Preserve IDGL's native graph objective in stage one.  The strict
        # representation is the induced square S, so its regularizers are
        # evaluated on that same matrix before any FairU refinement.
        iter_loss = compute_graph_regularization(
            first_square, x, self.smoothness_ratio,
            self.degree_ratio, self.sparsity_ratio,
        )

        for _ in range(self.max_iter - 1):
            node_vec_input = node_vec.detach()
            anchor_vec = node_vec_input[anchor_idx]
            new_r = torch.clamp(
                self.graph_learner2(node_vec_input, anchor=anchor_vec), min=0
            )
            new_square = compute_anchor_adj(new_r)
            blended = (
                self.update_adj_ratio * new_square
                + (1.0 - self.update_adj_ratio) * first_square
            )
            node_vec, output = classify(blended)
            last_square = blended
            n_iters += 1
            iter_loss = iter_loss + compute_graph_regularization(
                new_square, x, self.smoothness_ratio,
                self.degree_ratio, self.sparsity_ratio,
            )
            if not self.training or diff(
                    new_square, pre_square, first_square) < self.eps_adj:
                break
            pre_square = new_square

        self._iter_loss_cache = iter_loss / n_iters
        self._graph_fair_loss_cache = torch.tensor(0.0, device=x.device)
        self._last_backbone_structure = last_square
        if self._freeze_structure:
            self._frozen_structure_cache = last_square.detach()

        refined = (
            self.fair_ungsl(last_square)
            if self._fairu_enabled else last_square
        )
        if self._fairu_enabled:
            _, output = classify(refined)
        return output, refined, refined

    def _scalable_forward(self, x, adj):
        """Non-strict anchor-based [N, S] compatibility path.

        fair_mode == "D": apply psi per iteration and phi once to the final graph.
        fair_mode == "F": run psi-only iterations, then detach and apply psi and
                          phi before GCN classification.
        fair_mode == "G": use loss-driven IGFR without psi/phi graph modification.
                          fairness regularization on [N, anchor_num] adjacency.
        """
        if self._adj_norm_cache is None:
            with torch.no_grad():
                self._adj_norm_cache = (
                    self._paper_normalize(adj)
                    if self.paper_strict else normalize_adj(adj)
                ).detach()

        if self._freeze_structure:
            self.graph_learner.eval()
            self.graph_learner2.eval()
        x_drop = x if self._freeze_structure else F.dropout(
            x, self.feat_adj_dropout, training=self.training)

        # Sample anchors (UnGSL-compatible: fix indices after first forward)
        if self._fixed_anchor_idx is None:
            state_ids = self._fixed_anchor_idx_state.to(x_drop.device)
            if (
                state_ids.numel() == self.num_anchors
                and bool((state_ids >= 0).all())
                and bool((state_ids < x_drop.size(0)).all())
                and torch.unique(state_ids).numel() == state_ids.numel()
            ):
                self._fixed_anchor_idx = state_ids.clone()
            else:
                _, self._fixed_anchor_idx = sample_anchors(x_drop, self.num_anchors)
                self._fixed_anchor_idx_state.copy_(self._fixed_anchor_idx.detach())
        anchor_idx = self._fixed_anchor_idx
        if self._fixed_anchor_idx_state.device == anchor_idx.device:
            self._fixed_anchor_idx_state.copy_(anchor_idx.detach())
        anchor_feats = x_drop[anchor_idx]
        # The structure loss compares like-for-like representations.  Keep the
        # observed graph in its raw (pre-normalization) scale and select the
        # fixed anchor columns for the rectangular IDGL branch.
        self._structure_reference = self._select_anchor_columns(adj, anchor_idx).detach()

        # Scalable IDGL has a rectangular node-anchor structure, for which the
        # square N(B) operator is undefined.  Its native two-sided anchor
        # normalization is the documented approximation.  In paper_strict
        # mode we still remove the observed-graph skip branch so the refined
        # FairU structure is the sole effective message-passing input.
        effective_skip = 0.0 if self.paper_strict else self.graph_skip_conn

        # Apply the same mode dispatch as the dense path to node-anchor edges.
        if not self._fairu_enabled:
            _apply = lambda adj_m, idx: adj_m
        elif self.fair_mode == 'G':
            _apply = lambda adj_m, idx: adj_m  # identity
        elif self.fair_mode in ('D', 'F'):
            _apply = lambda adj_m, idx: self.fair_ungsl.apply_psi_only(adj_m, idx)
        else:
            _apply = self.fair_ungsl

        # Iteration 1
        if self._freeze_structure and getattr(self, '_frozen_structure_cache', None) is not None:
            node_anchor_adj = self._frozen_structure_cache
        else:
            node_anchor_adj = torch.clamp(
                self.graph_learner(x_drop, anchor=anchor_feats), min=0)
            if self._freeze_structure:
                self._frozen_structure_cache = node_anchor_adj.detach()

        # Per-iteration graph fairness loss (works with any mode)
        graph_fair_loss = torch.tensor(0.0, device=x.device)
        if self.graph_fair_weight > 0:
            graph_fair_loss = self._compute_graph_fair_loss(node_anchor_adj, anchor_idx)

        node_anchor_adj = _apply(node_anchor_adj, anchor_idx)

        # GCN with anchor MP + skip connection
        first_agg, node_vec, output = self.classifier(
            x, self._adj_norm_cache, node_anchor_adj,
            effective_skip, first=True)

        first_anchor_adj = node_anchor_adj
        pre_anchor_adj = node_anchor_adj
        n_iters = 1

        # Iterative refinement
        for i in range(self.max_iter - 1):
            # v5: debias hidden before feeding to graph_learner2
            node_vec_input = self._debias_hidden(node_vec.detach())
            # Use fixed anchor indices to extract hidden-layer anchor features
            anchor_vec = node_vec_input[anchor_idx]
            node_anchor_adj_new = torch.clamp(
                self.graph_learner2(node_vec_input, anchor=anchor_vec), min=0)

            # Accumulate graph fairness loss before psi/phi modification.
            if self.graph_fair_weight > 0:
                graph_fair_loss = graph_fair_loss + self._compute_graph_fair_loss(
                    node_anchor_adj_new, anchor_idx)

            node_anchor_adj_new = _apply(node_anchor_adj_new, anchor_idx)

            # Momentum blend
            anchor_adj_blend = (self.update_adj_ratio * node_anchor_adj_new
                                + (1 - self.update_adj_ratio) * first_anchor_adj)

            _, node_vec, output = self.classifier(
                x, self._adj_norm_cache, anchor_adj_blend,
                effective_skip, first=False, first_agg=first_agg,
                update_ratio=self.update_adj_ratio, first_anchor_adj=first_anchor_adj)

            n_iters += 1
            if not self.training or diff(node_anchor_adj_new, pre_anchor_adj, first_anchor_adj) < self.eps_adj:
                break
            pre_anchor_adj = node_anchor_adj_new

        self._iter_loss_cache = torch.tensor(0.0, device=x.device)
        self._graph_fair_loss_cache = graph_fair_loss / n_iters if self.graph_fair_weight > 0 else torch.tensor(0.0, device=x.device)

        last_adj = anchor_adj_blend if self.max_iter > 1 else node_anchor_adj
        self._last_backbone_structure = last_adj

        if self._fairu_enabled and self.fair_mode == 'F':
            last_adj_fair = self.fair_ungsl(last_adj.detach(), anchor_idx)
            _, _, output_fair = self.classifier(
                x, self._adj_norm_cache, last_adj_fair,
                effective_skip, first=False, first_agg=first_agg,
                update_ratio=self.update_adj_ratio, first_anchor_adj=first_anchor_adj)
            self._output_fair_cache = output_fair
            return output, last_adj_fair, last_adj_fair
        elif self._fairu_enabled and self.fair_mode == 'D':
            last_adj_fair = self.fair_ungsl.apply_phi_only(last_adj, anchor_idx)
            _, _, output = self.classifier(
                x, self._adj_norm_cache, last_adj_fair,
                effective_skip, first=False, first_agg=first_agg,
                update_ratio=self.update_adj_ratio,
                first_anchor_adj=first_anchor_adj,
            )
            return output, last_adj_fair, last_adj_fair

        return output, last_adj, last_adj

    def get_iter_loss(self):
        return self._iter_loss_cache

    def get_graph_fair_loss(self):
        """Return accumulated per-iteration graph fairness loss (Mode G only)."""
        return self._graph_fair_loss_cache

    def base_parameters(self):
        return list(self.classifier.parameters())

    def graph_parameters(self):
        return list(self.graph_learner.parameters()) + list(self.graph_learner2.parameters())

    def ungsl_parameters(self):
        return self.fair_ungsl.ungsl_parameters()

    def fairness_parameters(self):
        return self.fair_ungsl.fairness_parameters()

    def freeze_backbone(self):
        for parameter in self.graph_learner.parameters():
            parameter.requires_grad_(False)
        for parameter in self.graph_learner2.parameters():
            parameter.requires_grad_(False)
        self.graph_learner.eval()
        self.graph_learner2.eval()
        previous = getattr(self, '_last_backbone_structure', None)
        self._frozen_structure_cache = (
            previous.detach() if previous is not None else None
        )
        self._freeze_structure = True
        # A frozen structure is obtained once at the first iteration; retaining
        # iterative graph updates would contradict the paper stage contract.
        self._unfrozen_max_iter = self.max_iter
        self.max_iter = 1

    def unfreeze_backbone(self):
        for parameter in self.graph_learner.parameters():
            parameter.requires_grad_(True)
        for parameter in self.graph_learner2.parameters():
            parameter.requires_grad_(True)
        self._freeze_structure = False
        self.max_iter = self._unfrozen_max_iter
        self._frozen_structure_cache = None
        self._last_backbone_structure = None

    @property
    def frozen_structure(self):
        return getattr(self, '_frozen_structure_cache', None)

    @property
    def anchor_indices(self):
        """Return persistent global IDs for the scalable node-anchor columns."""
        if self._fixed_anchor_idx is not None:
            return self._fixed_anchor_idx
        state_ids = self._fixed_anchor_idx_state
        if state_ids.numel() and bool((state_ids >= 0).all()):
            return state_ids
        return None
