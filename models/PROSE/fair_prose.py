"""
FairPROSE: PROSE + FairUnGSL integration.

PROSE learns graph structure via anchor-based multi-stage graph learning.
Unlike PROGNN (an O(N^2) parameterization) or GRCN (feature similarity),
PROSE uses anchor nodes and cosine similarity to learn a [N, anchor_num]
node-anchor adjacency matrix that is more memory efficient on large graphs.

FairUnGSL hooks into the node-anchor adjacency via FairAnchorUnGSL,
applying confidence filtering and fairness modulation
adapted to the [N, anchor_num] format.
"""

import sys
import os
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

_BACKBONE_DIR = os.path.dirname(__file__)
if _BACKBONE_DIR not in sys.path:
    sys.path.insert(0, _BACKBONE_DIR)

from graph_learners import Stage_GNN_learner
from model import GCN_Sparse, Anchor_GCL
from gcn import normalize_paper_adj
from FairUnGSLmodule import FairUnGSL as _SquareFairUnGSL
from utils import (get_feat_mask, split_batch, normalize, torch_sparse_eye,
                   compute_anchor_adj, add_graph_degree_loss)


class _LegacyFairAnchorUnGSL(nn.Module):
    """FairUnGSL adapted for anchor-based adjacency [N, anchor_num].

    Applies v4 fairness-aware edge refinement to node-anchor adjacency.
    Each call receives anchor_nodes_idx to identify which nodes are anchors.
    """

    def __init__(self, n_nodes, entropy, sensitive, conf, device='cuda:0'):
        super().__init__()

        self.fair_mode = conf.get('fair_mode', 'default')

        self.thresholds = nn.Parameter(torch.FloatTensor(n_nodes, 1))
        self.thresholds.data.fill_(conf.get('init_value', 0.5))
        self.Beta = conf.get('beta', 0.1)

        confidence = torch.exp(-entropy).to(device)
        self.register_buffer('confidence_vector', confidence)
        self.register_buffer('uncertainty_vector', 1.0 - confidence)
        self.register_buffer('sensitive', sensitive.float().to(device))

        if self.fair_mode == 'E':
            self.delta_eps_learnable = nn.Parameter(torch.FloatTensor(n_nodes, 1))
            self.delta_eps_learnable.data.fill_(conf.get('delta_eps_init', 0.0))
            self.delta_eps = 0.0
        else:
            self.lambdas = nn.Parameter(torch.FloatTensor(n_nodes, 1))
            self.lambdas.data.fill_(conf.get('lambda_init', 0.0))
            self.delta_eps = float(conf.get('delta_eps', 0.0))

        self.use_fairdrop = bool(conf.get('use_fairdrop', False))

    def forward(self, node_anchor_adj, anchor_nodes_idx):
        """Apply FairUnGSL to node-anchor adjacency.

        Parameters
        ----------
        node_anchor_adj : torch.Tensor [N, anchor_num]
            Node-anchor adjacency matrix.
        anchor_nodes_idx : torch.Tensor [anchor_num]
            Indices of anchor nodes.

        Returns
        -------
        torch.Tensor [N, anchor_num]
            Refined node-anchor adjacency.
        """
        n_nodes = node_anchor_adj.shape[0]

        # Broadcast anchor confidence and uncertainty to [N, anchor_num].
        conf_anchors = self.confidence_vector[anchor_nodes_idx].unsqueeze(0)  # [1, anchor_num]
        uncert_anchors = self.uncertainty_vector[anchor_nodes_idx].unsqueeze(0)  # [1, anchor_num]

        # Cross-group indicator: [N, anchor_num]
        sens_nodes = self.sensitive.unsqueeze(1)  # [N, 1]
        sens_anchors = self.sensitive[anchor_nodes_idx].unsqueeze(0)  # [1, anchor_num]
        delta = (sens_nodes - sens_anchors).abs()  # [N, anchor_num]

        # Threshold computation
        if self.fair_mode == 'E':
            eps_per_edge = self.thresholds - self.delta_eps_learnable * delta
        else:
            eps_per_edge = self.thresholds - self.delta_eps * delta

        # Confidence-based filtering
        weight = torch.sigmoid(conf_anchors - eps_per_edge) / 0.5

        # v4 Direction A: FairDrop for same-group failed edges (training only)
        if self.use_fairdrop and self.training:
            bernoulli_kept = torch.bernoulli(torch.full_like(weight, self.Beta))
            failed = (weight < 1)
            same_group = (delta < 0.5)
            beta_full = torch.full_like(weight, self.Beta)
            mask = torch.where(
                failed & same_group, bernoulli_kept,
                torch.where(failed, beta_full, weight),
            )
        else:
            mask = torch.where(weight >= 1, weight, self.Beta)

        if self.fair_mode == 'E':
            return node_anchor_adj * mask
        else:
            lambda_vals = torch.sigmoid(self.lambdas)
            phi = 1.0 - lambda_vals * delta * uncert_anchors
            return node_anchor_adj * mask * phi

    def apply_psi_only(self, node_anchor_adj, anchor_nodes_idx):
        """Apply only psi (confidence filtering), without phi.

        Mode D: used during iterative graph learning.
        """
        conf_anchors = self.confidence_vector[anchor_nodes_idx].unsqueeze(0)
        sens_nodes = self.sensitive.unsqueeze(1)
        sens_anchors = self.sensitive[anchor_nodes_idx].unsqueeze(0)
        delta = (sens_nodes - sens_anchors).abs()

        eps_per_edge = self.thresholds - self.delta_eps * delta
        weight = torch.sigmoid(conf_anchors - eps_per_edge) / 0.5

        if self.use_fairdrop and self.training:
            bernoulli_kept = torch.bernoulli(torch.full_like(weight, self.Beta))
            failed = (weight < 1)
            same_group = (delta < 0.5)
            beta_full = torch.full_like(weight, self.Beta)
            mask = torch.where(
                failed & same_group, bernoulli_kept,
                torch.where(failed, beta_full, weight),
            )
        else:
            mask = torch.where(weight >= 1, weight, self.Beta)

        return node_anchor_adj * mask

    def apply_phi_only(self, node_anchor_adj, anchor_nodes_idx):
        """Apply only phi (fairness modulation), without psi.

        Mode D: used once on the final graph output.
        """
        sens_nodes = self.sensitive.unsqueeze(1)
        sens_anchors = self.sensitive[anchor_nodes_idx].unsqueeze(0)
        delta = (sens_nodes - sens_anchors).abs()

        uncert_anchors = self.uncertainty_vector[anchor_nodes_idx].unsqueeze(0)

        lambda_vals = torch.sigmoid(self.lambdas)
        phi = 1.0 - lambda_vals * delta * uncert_anchors

        return node_anchor_adj * phi

    def ungsl_parameters(self):
        return [self.thresholds]

    def fairness_parameters(self):
        if self.fair_mode == 'E':
            return [self.delta_eps_learnable]
        return [self.lambdas]


class FairPROSE(nn.Module):
    """PROSE + FairUnGSL model for fair graph structure learning.

    Architecture:
    1. Stage_GNN_learner: anchor-based multi-stage graph learning
    2. FairAnchorUnGSL: fairness-aware edge refinement on [N, anchor_num]
    3. GCN_Sparse classifier: node classification with anchor message passing
    4. Anchor_GCL: contrastive learning (optional)
    """

    def __init__(self, n_nodes, n_feat, n_class, entropy, sensitive, conf, device='cuda:0'):
        super().__init__()

        self.n_nodes = n_nodes
        self.device = device
        self.paper_strict = bool(conf.get('paper_strict', False))
        self.paper_square_max_nodes = int(conf.get('paper_square_max_nodes', 5000))
        if self.paper_strict and self.n_nodes > self.paper_square_max_nodes:
            raise ValueError(
                f"PROSE paper_strict requires the exact square S induced by its "
                f"anchor operator; n_nodes={self.n_nodes} exceeds the explicit "
                f"paper_square_max_nodes={self.paper_square_max_nodes}. The native "
                f"rectangular FairU shortcut is not the paper operator. Provide "
                f"enough memory and raise the limit deliberately, or run a clearly "
                f"labelled non-strict anchor approximation."
            )

        # --- PROSE hyperparameters ---
        self.anchor_num = conf.get('anchor_num', min(700, n_nodes // 2))
        self.emb_fusion_ratio = conf.get('emb_fusion_ratio', 0.35)
        self.anchor_weight = conf.get('anchor_weight', 0.03)
        # ``tau`` in the manuscript is FairU's fixed gate scale (2).  PROSE's
        # optional bootstrap has a separate name to avoid accidentally using
        # that gate constant as an interpolation weight.
        self.tau = conf.get('bootstrap_tau', 1.0)
        self.bootstrap_interval = conf.get('bootstrap_interval', 0)
        self.head_tail_mi = conf.get('head_tail_mi', 1)
        self.mi_ratio = conf.get('mi_ratio', 0.1)
        self.maskfeat_rate_anchor = conf.get('maskfeat_rate_anchor', 0.2)
        self.maskfeat_rate_learner = conf.get('maskfeat_rate_learner', 0.2)
        self.contrast_batch_size = conf.get('contrast_batch_size', 0)

        n_hidden = conf.get('n_hidden', 64)
        dropout = conf.get('dropout', 0.5)

        # --- Graph Learner ---
        stage_ks = conf.get('stage_ks', [])
        self.graph_learner = Stage_GNN_learner(
            isize=n_feat,
            osize=conf.get('hidden_dim_cls', n_hidden),
            head_num=conf.get('head_num', 6),
            sparse=True,
            ks=stage_ks,
            anchor_adj_fusion_ratio=conf.get('anchor_adj_fusion_ratio', 0.95),
            epsilon=conf.get('epsilon', 0.1),
        )

        # --- Classifier ---
        self.classifier = GCN_Sparse(
            nfeat=n_feat,
            nhid=conf.get('hidden_dim_cls', n_hidden),
            nclass=n_class,
            graph_hops=conf.get('nlayers_cls', 2),
            dropout=conf.get('dropout_cls', dropout),
            batch_norm=conf.get('bn_cls', False),
        )

        # --- Contrastive Learning ---
        if self.head_tail_mi:
            self.contrastive = Anchor_GCL(
                nlayers=conf.get('nlayers', 2),
                in_dim=n_feat,
                hidden_dim=conf.get('hidden_dim', n_hidden),
                emb_dim=conf.get('rep_dim', 32),
                proj_dim=conf.get('proj_dim', 16),
                dropout=dropout,
                dropout_adj=conf.get('dropedge_rate', 0.25),
            )
        else:
            self.contrastive = None

        # Fair mode
        self.fair_mode = conf.get('fair_mode', 'default')

        # --- FairAnchorUnGSL module ---
        fair_conf = {
            'init_value': conf.get('init_value', 0.5),
            'beta': conf.get('beta', 0.1),
            # ``tau`` is the shared FairU gate constant.  ``fairu_tau`` is
            # accepted as an explicit legacy alias; both are validated as 2.0
            # by config_schema when supplied.
            'tau': conf.get('fairu_tau', conf.get('tau', 2.0)),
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

        if self.paper_strict:
            print("  Using exact square PROSE operator + FairUnGSL")
            self.fair_ungsl = _SquareFairUnGSL(
                n_nodes, entropy, sensitive, fair_conf, device
            )
        else:
            print(f"  Using non-strict FairAnchorUnGSL (anchor_num={self.anchor_num}, fair_mode={self.fair_mode})")
            self.fair_ungsl = FairAnchorUnGSL(n_nodes, entropy, sensitive, fair_conf, device)

        # Persist the bootstrapped anchor graph so checkpoint restoration does
        # not combine selected-epoch weights with a later epoch's structure.
        self.register_buffer('_anchor_adj', None)
        self._adj_norm_cache = None  # interface compat with FairGRCN (contrastive path in train.py)
        self._epoch = 0
        # Anchor identity is part of a run's resolved configuration.  Reusing
        # it during validation/test makes checkpoint selection deterministic
        # and prevents a fresh random graph from being evaluated each call.
        self._anchor_nodes_idx = None
        # Persist the sampled global IDs in checkpoints.  Older checkpoints
        # lack this buffer and are intentionally handled by the exporter via
        # an explicit --anchor-indices artifact.
        self.register_buffer(
            '_anchor_nodes_idx_state',
            torch.full((self.anchor_num,), -1, dtype=torch.long),
            persistent=True,
        )
        self._freeze_structure = bool(conf.get('freeze_backbone', False))
        # Strict FairU prediction uses the refined structure as its only
        # message-passing view.  PROSE's observed-anchor interpolation remains
        # available for legacy/joint runs.
        self._stage = 'fairu'
        self._fairu_enabled = True
        self._last_backbone_structure = None

    def set_stage(self, stage):
        """Select raw PROSE pretraining or FairU refinement."""
        stage = str(stage).lower()
        if stage not in {'backbone', 'fairu'}:
            raise ValueError("stage must be 'backbone' or 'fairu'")
        self._stage = stage
        self._fairu_enabled = stage == 'fairu'

    def _ensure_anchor_adj(self, adj):
        """Initialize and cache the normalized anchor adjacency."""
        if self._anchor_adj is None:
            with torch.no_grad():
                if adj.is_sparse:
                    adj_with_loop = adj + torch_sparse_eye(adj.shape[0]).to(adj.device)
                else:
                    adj_with_loop = adj + torch.eye(adj.shape[0], device=adj.device)
                self._anchor_adj = normalize(adj_with_loop, 'sym', adj.is_sparse)

    @staticmethod
    def _select_anchor_columns(adj, anchor_idx):
        """Extract raw ``A[:, anchor_idx]`` without sparse densification."""
        anchor_idx = torch.as_tensor(
            anchor_idx, dtype=torch.long, device=adj.device
        ).reshape(-1)
        if not adj.is_sparse:
            return adj.index_select(1, anchor_idx)
        coalesced = adj.coalesce()
        n_nodes = int(adj.shape[0])
        n_anchor = int(anchor_idx.numel())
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

    def forward(self, x, adj):
        """Forward pass.

        Parameters
        ----------
        x : torch.Tensor [N, F]
            Node features.
        adj : torch.Tensor [N, N]
            Original adjacency (sparse).

        Returns
        -------
        output : torch.Tensor [N, C]
            Classification logits.
        node_anchor_adj : torch.Tensor [N, anchor_num]
            Learned node-anchor adjacency after fairness refinement.
        node_anchor_adj : torch.Tensor
            Same as above (for interface compatibility).
        """
        self._ensure_anchor_adj(adj)
        self._epoch += 1

        # 1. Select anchors once per run (the paper's structure is fixed while
        # FairU-GSL is optimized).  This also keeps validation/test stochasticity
        # out of the model-selection score.
        if self._anchor_nodes_idx is None:
            state_ids = self._anchor_nodes_idx_state.to(x.device)
            if (
                state_ids.numel() == self.anchor_num
                and bool((state_ids >= 0).all())
                and bool((state_ids < x.size(0)).all())
                and torch.unique(state_ids).numel() == state_ids.numel()
            ):
                self._anchor_nodes_idx = state_ids.clone()
            else:
                self._anchor_nodes_idx = torch.randperm(
                    x.size(0), device=x.device)[:self.anchor_num]
                self._anchor_nodes_idx_state.copy_(self._anchor_nodes_idx.detach())
        anchor_nodes_idx = self._anchor_nodes_idx.to(x.device)
        if self._anchor_nodes_idx_state.device == anchor_nodes_idx.device:
            self._anchor_nodes_idx_state.copy_(anchor_nodes_idx.detach())

        # 2. Graph learning: produce node-anchor adjacency [N, anchor_num]
        if self._freeze_structure and getattr(self, '_learned_anchor_cache', None) is not None:
            node_anchor_adj = self._learned_anchor_cache
        else:
            if self._freeze_structure:
                self.graph_learner.eval()
                # ``forward_anchor`` reuses the first classifier encoder.  Its
                # dropout/batch-norm state must also be deterministic while S
                # is materialized; restore the predictor's training state
                # immediately afterwards.
                classifier_was_training = self.classifier.training
                self.classifier.eval()
                try:
                    node_anchor_adj = self.graph_learner.forward_anchor(
                        x, self._anchor_adj, anchor_nodes_idx,
                        self.classifier.graph_encoders[0],
                        self.emb_fusion_ratio,
                    )
                finally:
                    self.classifier.train(classifier_was_training)
            else:
                node_anchor_adj = self.graph_learner.forward_anchor(
                    x, self._anchor_adj, anchor_nodes_idx,
                    self.classifier.graph_encoders[0],
                    self.emb_fusion_ratio,
                )
            if self._freeze_structure:
                self._learned_anchor_cache = node_anchor_adj.detach()

        # Keep an untouched copy for the stage boundary; the local variable is
        # rewritten by the legacy D/F ablation branches below.
        raw_node_anchor_adj = node_anchor_adj

        if self.paper_strict:
            # anchor_mp in PROSE computes exactly
            #   S = row_normalize(R) @ column_normalize(R).T.
            # Materialize that induced N x N backbone structure *before* FairU;
            # refining R first and expanding afterwards is a different operator.
            raw_square = compute_anchor_adj(raw_node_anchor_adj)
            self._last_backbone_structure = raw_square
            self._last_backbone_anchor = raw_node_anchor_adj
            self._last_anchor_nodes_idx = anchor_nodes_idx
            # PROSE's own stage-1 contrastive view still uses its native learner
            # representation; the predictor and FairU loss use the square S.
            self._last_node_anchor_adj = raw_node_anchor_adj
            self._structure_reference = adj
            refined = (
                self.fair_ungsl(raw_square)
                if self._fairu_enabled else raw_square
            )
            normalized = normalize_paper_adj(refined)
            output = self._classify_square(x, normalized)
            self._degree_loss = add_graph_degree_loss(
                raw_square, self.anchor_weight
            )
            return output, refined, refined

        # 3. FairUnGSL refinement on [N, anchor_num].  Stage one bypasses the
        # refinement so the learned anchor graph S is produced by PROSE alone.
        if not self._fairu_enabled:
            node_anchor_adj_fair = node_anchor_adj
        elif self.fair_mode == 'F':
            # Mode F: apply psi, detach, then apply psi and phi for classification.
            node_anchor_adj = self.fair_ungsl.apply_psi_only(node_anchor_adj, anchor_nodes_idx)
            node_anchor_adj_fair = self.fair_ungsl(node_anchor_adj.detach(), anchor_nodes_idx)
        elif self.fair_mode == 'D':
            node_anchor_adj = self.fair_ungsl.apply_psi_only(node_anchor_adj, anchor_nodes_idx)
            node_anchor_adj_fair = self.fair_ungsl.apply_phi_only(node_anchor_adj, anchor_nodes_idx)
        else:
            node_anchor_adj = self.fair_ungsl(node_anchor_adj, anchor_nodes_idx)
            node_anchor_adj_fair = node_anchor_adj

        self._last_backbone_structure = raw_node_anchor_adj

        # Cache for contrastive loss and bootstrapping
        self._last_anchor_nodes_idx = anchor_nodes_idx
        self._last_node_anchor_adj = node_anchor_adj_fair
        # Structural loss uses a reference with the same representation as S.
        # For the scalable anchor path select columns from the *raw* observed
        # graph; using the normalized/looped backbone cache would change the
        # scale of Eq. (17) and can double-count self-loops.
        if self.n_nodes > 5000:
            self._structure_reference = self._select_anchor_columns(
                adj, anchor_nodes_idx
            ).detach()
        else:
            self._structure_reference = adj

        # 4. Classification with anchor message passing and the refined graph.
        output = self._classify_with_fusion(x, node_anchor_adj_fair)

        # 5. On small graphs, approximate [N, N] from [N, anchor_num].
        # Skip this fairness-loss path above 5,000 nodes to avoid O(N^2) memory.
        if self.n_nodes <= 5000:
            adj_approx = compute_anchor_adj(node_anchor_adj_fair)
            self._degree_loss = add_graph_degree_loss(adj_approx, self.anchor_weight)
            return output, adj_approx, adj_approx
        else:
            self._degree_loss = torch.tensor(0.0, device=x.device)
            return output, node_anchor_adj_fair, node_anchor_adj_fair

    def _classify_square(self, x, normalized_adj):
        """Reuse PROSE's predictor weights with the paper's square N(B)."""
        h = x
        encoders = self.classifier.graph_encoders
        for encoder in encoders[:-1]:
            h = encoder(h, normalized_adj, anchor_mp=False, batch_norm=False)
            if encoder.bn is not None:
                h = encoder.bn(h)
            h = F.relu(h)
            h = F.dropout(h, self.classifier.dropout, training=self.training)
        return encoders[-1](
            h, normalized_adj, anchor_mp=False, batch_norm=False
        )

    def _classify_with_fusion(self, x, node_anchor_adj):
        """Classification using anchor message passing fused with original adj."""
        fusion = 1.0 if self.paper_strict else self.emb_fusion_ratio
        if fusion == 0.0:
            return self.classifier(x, self._anchor_adj)

        encoders = self.classifier.graph_encoders

        # In the strict protocol the refined anchor structure is the sole
        # predictor view.  Avoid even evaluating the observed branch (which
        # can be a large N x N sparse graph) when its fusion coefficient is
        # exactly zero.
        if fusion == 1.0:
            h = x
            for encoder in encoders[:-1]:
                h = encoder(h, node_anchor_adj, anchor_mp=True, batch_norm=False)
                if encoder.bn is not None:
                    h = encoder.bn(h)
                h = F.relu(h)
                h = F.dropout(h, self.classifier.dropout, training=self.training)
            return encoders[-1](h, node_anchor_adj,
                                anchor_mp=True, batch_norm=False)

        # First layer
        anchor_out = encoders[0](x, node_anchor_adj, anchor_mp=True, batch_norm=False)
        orig_out = encoders[0](x, self._anchor_adj, anchor_mp=False, batch_norm=False)
        h = fusion * anchor_out + (1 - fusion) * orig_out
        if encoders[0].bn is not None:
            h = encoders[0].bn(h)
        h = F.relu(h)
        h = F.dropout(h, self.classifier.dropout, training=self.training)

        # Middle layers
        for encoder in encoders[1:-1]:
            anchor_out = encoder(h, node_anchor_adj, anchor_mp=True, batch_norm=False)
            orig_out = encoder(h, self._anchor_adj, anchor_mp=False, batch_norm=False)
            h = fusion * anchor_out + (1 - fusion) * orig_out
            if encoder.bn is not None:
                h = encoder.bn(h)
            h = F.relu(h)
            h = F.dropout(h, self.classifier.dropout, training=self.training)

        # Last layer
        anchor_out = encoders[-1](h, node_anchor_adj, anchor_mp=True, batch_norm=False)
        orig_out = encoders[-1](h, self._anchor_adj, anchor_mp=False, batch_norm=False)
        output = fusion * anchor_out + (1 - fusion) * orig_out

        return output

    def compute_contrastive_loss(self, x):
        """Compute contrastive loss between anchor view and learned view.

        Must be called AFTER forward().
        """
        if self.contrastive is None or not self.head_tail_mi:
            return torch.tensor(0.0, device=x.device)

        # View 1: anchor graph (original adj with feature masking)
        if self.maskfeat_rate_anchor:
            mask_v1, _ = get_feat_mask(x, self.maskfeat_rate_anchor)
            x_v1 = x * (1 - mask_v1)
        else:
            x_v1 = x

        z1, _ = self.contrastive(x_v1, self._anchor_adj, anchor_mp=False, batch_norm=False)

        # View 2: learned graph (with feature masking)
        if self.maskfeat_rate_learner:
            mask_v2, _ = get_feat_mask(x, self.maskfeat_rate_learner)
            x_v2 = x * (1 - mask_v2)
        else:
            x_v2 = x

        if self.paper_strict:
            learner_view = normalize_paper_adj(self._last_backbone_structure)
            z2, _ = self.contrastive(
                x_v2, learner_view, anchor_mp=False, batch_norm=False
            )
        else:
            z2, _ = self.contrastive(
                x_v2, self._last_node_anchor_adj, anchor_mp=True, batch_norm=False
            )

        # Compute contrastive loss (with batching if configured)
        if self.contrast_batch_size:
            node_idxs = list(range(x.shape[0]))
            batches = split_batch(node_idxs, self.contrast_batch_size)
            loss = torch.tensor(0.0, device=x.device)
            for batch in batches:
                weight = len(batch) / x.shape[0]
                loss = loss + Anchor_GCL.calc_loss(z1[batch], z2[batch]) * weight
        else:
            loss = Anchor_GCL.calc_loss(z1, z2)

        return self.mi_ratio * loss

    def maybe_bootstrap(self, epoch, node_anchor_adj):
        """Bootstrap from the primary forward's learned structure."""
        if self.tau < 1.0 and self._anchor_adj is not None:
            if self.bootstrap_interval == 0 or epoch % self.bootstrap_interval == 0:
                with torch.no_grad():
                    learned_full = compute_anchor_adj(node_anchor_adj)
                    self._anchor_adj = (
                        self._anchor_adj.to_dense() * self.tau
                        + learned_full.detach() * (1 - self.tau)
                    )

    def get_degree_loss(self):
        """Return degree regularization loss from last forward."""
        return self._degree_loss if hasattr(self, '_degree_loss') else torch.tensor(0.0)

    def base_parameters(self):
        """Classifier parameters."""
        return list(self.classifier.parameters())

    def graph_parameters(self):
        """Graph learner parameters."""
        return list(self.graph_learner.parameters())

    def ungsl_parameters(self):
        """UnGSL threshold parameters."""
        return self.fair_ungsl.ungsl_parameters()

    def fairness_parameters(self):
        """Fairness strength parameters."""
        return self.fair_ungsl.fairness_parameters()

    def contrastive_parameters(self):
        """Contrastive learning parameters."""
        if self.contrastive is not None:
            return list(self.contrastive.parameters())
        return []

    def freeze_backbone(self):
        for parameter in self.graph_learner.parameters():
            parameter.requires_grad_(False)
        if self.contrastive is not None:
            for parameter in self.contrastive.parameters():
                parameter.requires_grad_(False)
        self.graph_learner.eval()
        previous_anchor = getattr(self, '_last_backbone_anchor', None)
        previous_square = getattr(self, '_last_backbone_structure', None)
        if self.paper_strict:
            self._learned_anchor_cache = (
                previous_anchor.detach() if previous_anchor is not None else None
            )
            self._frozen_square_structure = (
                previous_square.detach() if previous_square is not None else None
            )
        else:
            self._learned_anchor_cache = (
                previous_square.detach() if previous_square is not None else None
            )
        self._freeze_structure = True

    def unfreeze_backbone(self):
        for parameter in self.graph_learner.parameters():
            parameter.requires_grad_(True)
        if self.contrastive is not None:
            for parameter in self.contrastive.parameters():
                parameter.requires_grad_(True)
        self._freeze_structure = False
        self._learned_anchor_cache = None
        self._frozen_square_structure = None
        self._last_backbone_structure = None
        self._last_backbone_anchor = None

    @property
    def frozen_structure(self):
        if self.paper_strict:
            return getattr(self, '_frozen_square_structure', None)
        return getattr(self, '_learned_anchor_cache', None)

    @property
    def anchor_indices(self):
        """Return the persistent global IDs defining node-anchor columns."""
        if self._anchor_nodes_idx is not None:
            return self._anchor_nodes_idx
        state_ids = self._anchor_nodes_idx_state
        if state_ids.numel() and bool((state_ids >= 0).all()):
            return state_ids
        return None


# One authoritative node-anchor implementation lives in the shared core.  The
# legacy class above is retained for source provenance, but constructors below
# (and IDGL's import of this symbol) resolve to the paper equations.
from FairUnGSLmodule import FairAnchorUnGSL as _PaperFairAnchorUnGSL
FairAnchorUnGSL = _PaperFairAnchorUnGSL
