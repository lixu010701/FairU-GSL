"""
FairSLAPS: SLAPS + FairUnGSL integration.

SLAPS (NeurIPS 2021, Fatemi et al.): Self-Learning Adjacency via Self-Supervision.
  - Graph learner: 2-layer MLP, inner product, then KNN sparsification
  - Core self-supervision: a Denoising Autoencoder masks features and
    reconstructs them through the learned graph
  - Training: two-phase (warmup DAE-only, then +CE)

FairSLAPS modifications:
  1. Replace UnGSL's SparseUnGSL with FairUnGSLmodule (psi + phi)
  2. Add feature-level debiasing BEFORE SLAPS to avoid DAE-fairness conflict
  3. Expose hidden representation `_hidden` for adversarial/contrastive losses
  4. Support entropy-weighted fairness loss, using UnGSL entropy as a
     per-node indicator of uncertain boundary nodes
"""

import sys
import os
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

from gcn import GCN, normalize_paper_adj
from FairUnGSLmodule import FairUnGSL, FairSparseUnGSL


def symmetrize(adj):
    """Force adjacency matrix to be symmetric."""
    return (adj + adj.T) / 2


def row_normalize(adj):
    """Paper normalization ``D^-1/2 (A+I) D^-1/2``.

    The historical helper name is retained because the SLAPS code calls it in
    two places, but the strict FairU path follows the manuscript's symmetric
    normalization rather than row normalization.
    """
    return normalize_paper_adj(adj)


def knn_sparsify(similarity, k):
    """Keep only top-k entries per row, zero others."""
    values, indices = similarity.topk(k, dim=-1)
    mask = torch.zeros_like(similarity).scatter_(-1, indices, 1.0)
    return similarity * mask


class SLAPSGraphLearner(nn.Module):
    """2-layer MLP + inner product + KNN (SLAPS-style graph learner).

    Initialization: identity weights (so MLP starts as identity),
    then it learns to refine features for better similarity computation.
    """

    def __init__(self, n_feat, hidden_dim, output_dim, k=20, non_linearity='relu'):
        super().__init__()
        self.k = k
        self.non_linearity = non_linearity

        # 2-layer MLP
        self.fc1 = nn.Linear(n_feat, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

        # Initialize: identity-like (SLAPS "mlp_knn_init" when in==out)
        if n_feat == output_dim and hidden_dim == n_feat:
            self.fc1.weight.data = torch.eye(n_feat)
            self.fc2.weight.data = torch.eye(n_feat)
            nn.init.zeros_(self.fc1.bias)
            nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        # Map features to graph-learning embeddings.
        h = self.fc1(x)
        h = F.relu(h)
        h = self.fc2(h)

        # L2 normalize for cosine similarity
        h = F.normalize(h, dim=-1, p=2)

        # Inner product similarity
        sim = h @ h.T

        # KNN sparsification
        sim = knn_sparsify(sim, self.k + 1)

        # Non-linearity (ReLU for non-negative edges)
        if self.non_linearity == 'relu':
            sim = F.relu(sim)
        elif self.non_linearity == 'elu':
            sim = F.elu(sim) + 1.0  # shift to non-negative

        return sim


class FairSLAPS(nn.Module):
    """SLAPS graph learner plus FairUnGSL and two GCN output heads.

    Forward flow:
        X -> optional feature debiasing -> MLP/KNN graph learner -> A_raw
        A_raw -> FairUnGSL (psi + phi) -> A_fair
        (masked_X, A_fair) -> GCN_DAE -> reconstruction -> loss_dae
        (X, A_fair) -> GCN classifier -> logits -> task/fairness losses
    """

    def __init__(self, n_nodes, n_feat, n_class, entropy, sensitive, conf, device='cuda:0'):
        super().__init__()

        self.n_nodes = n_nodes
        self.n_feat = n_feat
        self.n_class = n_class
        self.device = device

        n_hidden = conf.get('n_hidden', 64)
        hidden_adj = conf.get('hidden_adj', n_feat)  # MLP hidden dim for graph learner
        dropout = conf.get('dropout', 0.5)

        # Graph learner (SLAPS style: MLP + KNN)
        self.graph_learner = SLAPSGraphLearner(
            n_feat=n_feat,
            hidden_dim=hidden_adj,
            output_dim=n_feat,  # output same as input for identity init
            k=conf.get('k', 20),
            non_linearity=conf.get('non_linearity', 'relu'),
        )

        # FairUnGSL module (psi + phi), shared with the other backbones.
        # Use the sparse version for large graphs to avoid O(N^2) memory.
        use_sparse = conf.get('use_sparse_fair', n_nodes > 3000)
        fair_conf = {
            'init_value': conf.get('init_value', 0.5),
            'beta': conf.get('beta', 0.1),
            'tau': conf.get('tau', 2.0),
            'lambda_init': conf.get('lambda_init', 0.0),
            'delta_eps': conf.get('delta_eps', 0.2),
            'use_fairdrop': conf.get('use_fairdrop', True),
            'use_sfs': conf.get('use_sfs', conf.get('use_fairdrop', True)),
            'use_phi': conf.get('use_phi', True),
            'fair_mode': conf.get('fair_mode', 'default'),
            'delta_eps_init': conf.get('delta_eps_init', 0.0),
            'threshold_scope': conf.get('threshold_scope', 'node'),
            'sfs_scope': conf.get('sfs_scope', 'same'),
        }
        if use_sparse:
            self.fair_ungsl = FairSparseUnGSL(n_nodes, entropy, sensitive, fair_conf, device)
            print(f"  FairSLAPS using FairSparseUnGSL (n_nodes={n_nodes} > 3000)")
        else:
            self.fair_ungsl = FairUnGSL(n_nodes, entropy, sensitive, fair_conf, device)
            print(f"  FairSLAPS using FairUnGSL dense (n_nodes={n_nodes})")
        self._use_sparse_fair = use_sparse

        # Classifier GCN (main task head)
        self.classifier = GCN(n_feat, n_hidden, n_class, dropout)

        # DAE reconstruction head outputs the same dimension as the features.
        dae_hidden = conf.get('dae_hidden', n_hidden)
        self.gcn_dae = GCN(n_feat, dae_hidden, n_feat, dropout)

        # DAE mask ratio
        self.dae_mask_ratio = conf.get('dae_mask_ratio', 0.2)

        # v2: Graph fusion ratio (like GRCN)
        # adj_final = fusion * adj_learned + (1 - fusion) * adj_original
        # fusion=1.0: learned SLAPS graph; fusion=0.0: original graph;
        # fusion=0.5: an equal blend.
        self.fusion_ratio = conf.get('fusion_ratio', 0.5)

        # In the manuscript protocol the downstream predictor receives only
        # N(A_hat) produced from the learned/refined structure.  The observed
        # graph fusion below is retained for legacy experiments, but is
        # disabled for paper_strict runs so it cannot bypass FairU.
        self.paper_strict = bool(conf.get('paper_strict', False))

        # Cache for loss computation
        self._last_recon = None
        self._last_mask = None
        self._adj_orig_norm = None
        self._freeze_structure = bool(conf.get('freeze_backbone', False))
        self._stage = 'fairu'
        self._fairu_enabled = True
        self._last_backbone_structure = None

    def set_stage(self, stage):
        """Select raw SLAPS pretraining or FairU refinement."""
        stage = str(stage).lower()
        if stage not in {'backbone', 'fairu'}:
            raise ValueError("stage must be 'backbone' or 'fairu'")
        self._stage = stage
        self._fairu_enabled = stage == 'fairu'

    def forward(self, x, adj):
        """Forward pass with graph fusion (v2).

        Args:
            x: features [N, F]
            adj: original dataset adjacency [N, N] (sparse or dense)
        Returns:
            output: classifier logits [N, C]
            adj_fair: FairUnGSL-filtered adjacency
            adj_fair: (same, for interface with other backbones)
        """
        # Cache normalized original adj on first forward
        if self._adj_orig_norm is None:
            with torch.no_grad():
                self._adj_orig_norm = row_normalize(adj)

        # 1. Generate graph via MLP + KNN
        if self._freeze_structure:
            self.graph_learner.eval()
        if self._freeze_structure and getattr(self, '_learned_structure_cache', None) is not None:
            adj_raw = self._learned_structure_cache
        else:
            adj_raw = self.graph_learner(x)
            if self._freeze_structure:
                self._learned_structure_cache = adj_raw.detach()
        adj_raw = symmetrize(adj_raw)
        self._last_backbone_structure = adj_raw

        # 2. Refine only in stage two.  During stage one the predictor and the
        # SLAPS learner see the unmodified backbone structure S.
        adj_fair = self.fair_ungsl(adj_raw) if self._fairu_enabled else adj_raw

        # 3. Row-normalize the learned adjacency
        adj_learned_norm = row_normalize(adj_fair)

        # 3b. Legacy graph fusion.  The paper-faithful path must use the
        # normalized refined structure directly; otherwise the observed graph
        # would remain in the predictor after FairU refinement.
        if not self.paper_strict and self.fusion_ratio < 1.0:
            adj_norm = (self.fusion_ratio * adj_learned_norm
                        + (1.0 - self.fusion_ratio) * self._adj_orig_norm)
        else:
            adj_norm = adj_learned_norm

        # 4. DAE: mask features, reconstruct.  In the paper-strict two-stage
        # protocol the DAE belongs to backbone pretraining; after the freeze
        # boundary it must not run (even with frozen weights), because its
        # random feature mask would consume RNG state and make FairU/SFS
        # trajectories depend on an unused auxiliary branch.
        run_dae = self.training and (
            not self.paper_strict or self._stage == 'backbone'
        )
        if run_dae:
            mask = torch.bernoulli(
                torch.full_like(x, self.dae_mask_ratio))
            x_masked = x * (1 - mask)
            recon_logits = self.gcn_dae(x_masked, adj_norm)
            self._last_recon = recon_logits
            self._last_mask = mask
        else:
            self._last_recon = None
            self._last_mask = None

        # 5. Classification
        output = self.classifier(x, adj_norm)

        # Structure preservation is defined against the observed adjacency;
        # keep the reference explicit for the shared loss implementation.
        self._structure_reference = adj
        return output, adj_fair, adj_fair

    def get_dae_loss(self, features):
        """Compute DAE reconstruction loss on masked positions.

        Uses MSE (for continuous features, like our fairness datasets after
        feature_norm). Original SLAPS uses BCE which only works for binary/
        [0,1] features and is unstable for the normalized continuous range here.
        """
        if self._last_recon is None or self._last_mask is None:
            return torch.tensor(0.0, device=features.device)
        mask = self._last_mask > 0
        recon = self._last_recon
        if mask.sum() == 0:
            return torch.tensor(0.0, device=features.device)
        # MSE for continuous features
        loss = F.mse_loss(recon[mask], features[mask], reduction='mean')
        return loss

    def base_parameters(self):
        return list(self.classifier.parameters()) + list(self.gcn_dae.parameters())

    def graph_parameters(self):
        return list(self.graph_learner.parameters())

    def ungsl_parameters(self):
        return self.fair_ungsl.ungsl_parameters()

    def fairness_parameters(self):
        return self.fair_ungsl.fairness_parameters()

    def freeze_backbone(self):
        for parameter in self.graph_learner.parameters():
            parameter.requires_grad_(False)
        # The denoising head belongs to SLAPS pretraining, not to the strict
        # FairU stage whose trainable predictor is the classification head.
        for parameter in self.gcn_dae.parameters():
            parameter.requires_grad_(False)
        self.graph_learner.eval()
        previous = getattr(self, '_last_backbone_structure', None)
        self._learned_structure_cache = (
            previous.detach() if previous is not None else None
        )
        self._freeze_structure = True

    def unfreeze_backbone(self):
        for parameter in self.graph_learner.parameters():
            parameter.requires_grad_(True)
        for parameter in self.gcn_dae.parameters():
            parameter.requires_grad_(True)
        self._freeze_structure = False
        self._learned_structure_cache = None
        self._last_backbone_structure = None

    @property
    def frozen_structure(self):
        return getattr(self, '_learned_structure_cache', None)
