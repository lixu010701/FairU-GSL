"""
FairGRCN: GRCN + FairUnGSL integration.

Combines graph structure learning (GRCN-style) with fairness-aware
uncertainty-based edge refinement.
"""

import sys
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

# Support both package-level and direct script execution
# Ensure project root is on sys.path so shared modules can be imported.
_SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src'))
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)

# Shared modules at project root (models/gcn.py and FairUnGSLmodule.py)
from gcn import (
    GCN,
    normalize_adj,
    normalize_adj_sparse,
    normalize_paper_adj,
    normalize_paper_adj_sparse,
)
from FairUnGSLmodule import FairUnGSL, FairSparseUnGSL

# Local to this backbone (same directory)
try:
    from .graph_learner import GraphLearner
except ImportError:
    from graph_learner import GraphLearner


class FairGRCN(nn.Module):
    """
    GRCN + FairUnGSL model for fair graph structure learning.

    Architecture:
    1. GraphLearner: learn new adjacency from node embeddings
    2. FairUnGSL: refine adjacency with fairness-aware uncertainty masking
    3. Graph fusion: interpolate learned and original adjacency
    4. GCN classifier: node classification on fused graph

    Parameters
    ----------
    n_nodes : int
        Number of nodes.
    n_feat : int
        Number of input features.
    n_class : int
        Number of output classes.
    entropy : torch.Tensor
        Pre-computed node entropy [N].
    sensitive : torch.Tensor
        Binary sensitive attributes [N].
    conf : dict
        Configuration dictionary.
    device : str
        Device string.
    """

    def __init__(self, n_nodes, n_feat, n_class, entropy, sensitive, conf, device='cuda:0'):
        super(FairGRCN, self).__init__()

        # --- GCN classifier ---
        self.classifier = GCN(
            n_feat=n_feat,
            n_hid=conf.get('n_hidden', 64),
            n_class=n_class,
            dropout=conf.get('dropout', 0.5),
        )

        # --- Graph Learner ---
        self.graph_learner = GraphLearner(
            n_feat=n_feat,
            k=conf.get('k', 20),
        )

        # --- FairUnGSL module ---
        # Auto-select sparse vs dense based on graph size (OOM prevention)
        fair_conf = {
            'init_value': conf.get('init_value', 0.5),
            'beta': conf.get('beta', 0.1),
            'tau': conf.get('tau', 2.0),
            'lambda_init': conf.get('lambda_init', 0.0),
            # v4: group-conditional threshold offset and FairDrop hard drop.
            'delta_eps': conf.get('delta_eps', 0.2),
            'use_fairdrop': conf.get('use_fairdrop', True),
            'use_sfs': conf.get('use_sfs', conf.get('use_fairdrop', True)),
            'use_phi': conf.get('use_phi', True),
            'threshold_scope': conf.get('threshold_scope', 'node'),
            'sfs_scope': conf.get('sfs_scope', 'same'),
        }
        use_sparse = conf.get('use_sparse', n_nodes > 5000)
        if use_sparse:
            print(f"  Using FairSparseUnGSL (n_nodes={n_nodes} > 5000)")
            self.fair_ungsl = FairSparseUnGSL(n_nodes, entropy, sensitive, fair_conf, device)
        else:
            print(f"  Using FairUnGSL (dense, n_nodes={n_nodes})")
            self.fair_ungsl = FairUnGSL(n_nodes, entropy, sensitive, fair_conf, device)

        # Fusion weight
        self.fusion_ratio = conf.get('fusion_ratio', 0.5)

        # Never substitute S=A for GRCN in a paper-strict run.  The legacy
        # large-graph fallback remains available only when explicitly requested
        # in a non-strict diagnostic run and is recorded as such.
        self.paper_strict = bool(conf.get('paper_strict', False))
        default_skip = n_nodes > 5000 and not self.paper_strict
        self.skip_graph_learning = bool(
            conf.get('skip_graph_learning', default_skip)
        )
        if self.paper_strict and self.skip_graph_learning:
            raise ValueError(
                "GRCN paper_strict=true does not permit skip_graph_learning=true: "
                "S=A is an observed-graph control, not GRCN graph learning. "
                "Set skip_graph_learning=false and provide sufficient memory, "
                "or label the run as a non-strict control."
            )
        self.execution_branch = {
            'structure_path': (
                'observed_graph_fallback_non_strict'
                if self.skip_graph_learning else 'dense_knn_graph_learning'
            ),
            'skip_graph_learning': self.skip_graph_learning,
        }
        if self.skip_graph_learning:
            print(f"  Non-strict observed-graph control (n_nodes={n_nodes}); GRCN learning is disabled")

        # Cached normalized adjacency (set on first forward call)
        self._adj_norm_cache = None
        self._adj_dense_cache = None
        self._freeze_structure = bool(conf.get('freeze_backbone', False))
        # ``paper_strict`` selects the manuscript operator for every GCN view.
        # Keep the legacy normalizer available for explicitly non-strict runs.
        self._stage = 'fairu'
        self._fairu_enabled = True
        self._last_backbone_structure = None

    def set_stage(self, stage):
        """Select the raw-backbone (stage one) or FairU (stage two) path."""
        stage = str(stage).lower()
        if stage not in {'backbone', 'fairu'}:
            raise ValueError("stage must be 'backbone' or 'fairu'")
        self._stage = stage
        self._fairu_enabled = stage == 'fairu'

    def forward(self, x, adj):
        """
        Forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Node features [N, F].
        adj : torch.Tensor
            Original adjacency matrix [N, N] (fixed, does not change).

        Returns
        -------
        output : torch.Tensor
            Classification logits [N, C].
        adj_new : torch.Tensor
            Adjacency after FairUnGSL refinement.
        adj_final : torch.Tensor
            Final adjacency used for classification.
        """
        if self._freeze_structure:
            self.graph_learner.eval()
        # Cache normalized original adj (computed once, stays on GPU)
        if self._adj_norm_cache is None:
            with torch.no_grad():
                if self.skip_graph_learning:
                    # Large graph: use sparse normalization to avoid OOM
                    adj_sp = adj if adj.is_sparse else adj.to_sparse()
                    if self.paper_strict:
                        self._adj_norm_cache = normalize_paper_adj_sparse(adj_sp).detach()
                    else:
                        self._adj_norm_cache = normalize_adj_sparse(adj_sp).detach()
                else:
                    if self.paper_strict:
                        self._adj_norm_cache = normalize_paper_adj(adj).detach()
                    else:
                        self._adj_norm_cache = normalize_adj(adj).detach()

        if self.skip_graph_learning:
            # Large-graph fallback: the observed adjacency is the backbone
            # output S.  Crucially, stage two still feeds FairU(S) to the GCN;
            # the old path used the unrefined observed graph for prediction.
            if self._freeze_structure:
                if getattr(self, '_learned_structure_cache', None) is None:
                    self._learned_structure_cache = adj.detach()
                structure = self._learned_structure_cache
            else:
                structure = adj
        else:
            # Full mode: learn S, optionally fuse it with the observed graph as
            # part of the GRCN backbone, then apply FairU to that fixed S.
            if self._adj_dense_cache is None:
                with torch.no_grad():
                    self._adj_dense_cache = (
                        adj.to_dense() if adj.is_sparse else adj
                    ).detach()

            if self._freeze_structure and getattr(
                    self, '_learned_structure_cache', None) is not None:
                structure = self._learned_structure_cache
            else:
                learned = self.graph_learner(x, self._adj_norm_cache)
                structure = (
                    self.fusion_ratio * learned
                    + (1.0 - self.fusion_ratio) * self._adj_dense_cache
                )
                if self._freeze_structure:
                    self._learned_structure_cache = structure.detach()
                    structure = self._learned_structure_cache

        refined = self.fair_ungsl(structure) if self._fairu_enabled else structure
        self._last_backbone_structure = structure
        refined_norm = (
            normalize_paper_adj(refined)
            if self.paper_strict
            else normalize_adj(refined)
        )
        output = self.classifier(x, refined_norm)
        self._structure_reference = adj
        return output, refined, refined

    def base_parameters(self):
        """GCN classifier parameters."""
        return list(self.classifier.parameters())

    def graph_parameters(self):
        """Graph learner parameters."""
        return self.graph_learner.graph_parameters()

    def ungsl_parameters(self):
        """UnGSL threshold parameters."""
        return self.fair_ungsl.ungsl_parameters()

    def fairness_parameters(self):
        """Fairness strength parameters."""
        return self.fair_ungsl.fairness_parameters()

    def freeze_backbone(self):
        """Freeze the learned structure for the paper's FairU stage.

        ``S`` is then cached on the first forward call and only the downstream
        predictor, epsilon, and lambda parameters remain trainable.
        """
        for parameter in self.graph_learner.parameters():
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
        self._freeze_structure = False
        self._learned_structure_cache = None
        self._last_backbone_structure = None

    def freeze_fairu_auxiliaries(self):
        """Compatibility hook for the strict two-stage runner."""
        return None

    @property
    def frozen_structure(self):
        return getattr(self, '_learned_structure_cache', None)
