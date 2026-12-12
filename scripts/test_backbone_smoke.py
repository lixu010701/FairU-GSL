#!/usr/bin/env python3
"""Tiny CPU checks for strict backbone execution and freezing contracts.

These tests use synthetic six-node tensors only.  They verify code paths and
gradients; they are not paper experiments and produce no manuscript results.
Sparse DGL execution is intentionally outside this dependency-light smoke test.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
for backbone in ("GRCN", "PROGNN", "PROSE", "IDGL", "SLAPS", "SUBLIME"):
    path = REPO_ROOT / "models" / backbone
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from fair_grcn import FairGRCN  # noqa: E402
from fair_idgl import FairIDGL  # noqa: E402
from fair_prognn import FairPROGNN  # noqa: E402
from fair_prose import FairPROSE  # noqa: E402
from fair_slaps import FairSLAPS  # noqa: E402
from fair_sublime import FGP as SUBLIMEFGP  # noqa: E402
from fair_sublime import FairSUBLIME  # noqa: E402


class StrictBackboneSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        cls.n = 6
        cls.x = torch.randn(cls.n, 3)
        cls.adj = torch.tensor([
            [0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ])
        cls.sensitive = torch.tensor([0, 0, 0, 1, 1, 1])
        cls.entropy = torch.linspace(0.1, 0.5, cls.n)
        cls.base = {
            "n_hidden": 4,
            "dropout": 0.0,
            "paper_strict": True,
            "freeze_backbone": False,
            "init_value": 0.5,
            "beta": 0.1,
            "tau": 2.0,
            "delta_eps": 0.2,
            "use_sfs": False,
            "use_phi": True,
            "sfs_scope": "same",
        }

    def assert_square_freeze(self, model):
        model.eval()
        model.set_stage("backbone")
        with torch.no_grad():
            output, structure, _ = model(self.x, self.adj)
        self.assertEqual(output.shape, (self.n, 2))
        self.assertEqual(structure.shape, (self.n, self.n))
        model.freeze_backbone()
        frozen = model.frozen_structure
        self.assertIsNotNone(frozen)
        self.assertEqual(frozen.shape, (self.n, self.n))
        self.assertFalse(frozen.requires_grad)
        before = frozen.detach().clone()
        model.set_stage("fairu")
        model.train()
        output, refined, _ = model(self.x, self.adj)
        self.assertEqual(output.shape, (self.n, 2))
        self.assertEqual(refined.shape, (self.n, self.n))
        torch.testing.assert_close(model.frozen_structure, before)
        self.assertTrue(all(not p.requires_grad for p in model.graph_parameters()))

    def test_grcn_strict_path_and_fallback_guard(self):
        model = FairGRCN(
            self.n, 3, 2, self.entropy, self.sensitive,
            dict(self.base, k=2, fusion_ratio=0.5, skip_graph_learning=False),
            "cpu",
        )
        self.assert_square_freeze(model)
        with self.assertRaisesRegex(ValueError, "does not permit"):
            FairGRCN(
                self.n, 3, 2, self.entropy, self.sensitive,
                dict(self.base, k=2, skip_graph_learning=True), "cpu",
            )

    def test_prognn_regularization_gradient_and_freeze(self):
        conf = dict(
            self.base,
            prognn_symmetric=True,
            prognn_gamma=0.1,
            prognn_alpha=1e-3,
            prognn_beta=1e-2,
            prognn_lambda=1e-2,
        )
        model = FairPROGNN(self.n, 3, 2, self.entropy, self.sensitive, conf, "cpu")
        model.train()
        model.set_stage("backbone")
        output, structure, _ = model(self.x, self.adj)
        regularization = model.compute_graph_reg_loss()
        self.assertEqual(structure.shape, (self.n, self.n))
        self.assertTrue(torch.isfinite(regularization))
        (output.sum() + regularization).backward()
        self.assertTrue(any(p.grad is not None for p in model.graph_parameters()))
        model.zero_grad(set_to_none=True)
        self.assert_square_freeze(model)

    def test_slaps_dae_gradient_and_strict_stage_two_freeze(self):
        conf = dict(
            self.base,
            hidden_adj=4,
            dae_hidden=4,
            dae_mask_ratio=1.0,
            k=2,
            non_linearity="relu",
            fusion_ratio=0.5,
        )
        model = FairSLAPS(self.n, 3, 2, self.entropy, self.sensitive, conf, "cpu")
        model.train()
        model.set_stage("backbone")
        output, structure, _ = model(self.x, self.adj)
        dae_loss = model.get_dae_loss(self.x)
        self.assertEqual(structure.shape, (self.n, self.n))
        self.assertTrue(torch.isfinite(dae_loss))
        self.assertGreater(float(dae_loss.detach()), 0.0)
        (output.sum() + dae_loss).backward()
        self.assertTrue(any(p.grad is not None for p in model.graph_parameters()))
        model.zero_grad(set_to_none=True)
        self.assert_square_freeze(model)
        self.assertIsNone(model._last_recon)
        self.assertIsNone(model._last_mask)
        self.assertTrue(all(not p.requires_grad for p in model.gcn_dae.parameters()))

    def test_prose_contrastive_gradient_square_freeze_and_limit(self):
        conf = dict(
            self.base,
            anchor_num=2,
            hidden_dim_cls=4,
            hidden_dim=4,
            rep_dim=4,
            proj_dim=2,
            nlayers_cls=2,
            nlayers=2,
            head_num=2,
            stage_ks=[],
            head_tail_mi=1,
            maskfeat_rate_anchor=0.0,
            maskfeat_rate_learner=0.0,
            dropedge_rate=0.0,
            paper_square_max_nodes=10,
        )
        model = FairPROSE(self.n, 3, 2, self.entropy, self.sensitive, conf, "cpu")
        model.train()
        model.set_stage("backbone")
        output, _, _ = model(self.x, self.adj)
        contrastive = model.compute_contrastive_loss(self.x)
        self.assertTrue(torch.isfinite(contrastive))
        (output.sum() + contrastive).backward()
        self.assertTrue(any(p.grad is not None for p in model.graph_parameters()))
        self.assertTrue(any(p.grad is not None for p in model.contrastive_parameters()))
        model.zero_grad(set_to_none=True)
        self.assert_square_freeze(model)
        with self.assertRaisesRegex(ValueError, "paper_square_max_nodes"):
            FairPROSE(
                self.n, 3, 2, self.entropy, self.sensitive,
                dict(conf, paper_square_max_nodes=5), "cpu",
            )

    def test_idgl_native_regularization_square_freeze_and_limit(self):
        conf = dict(
            self.base,
            scalable_run=True,
            num_anchors=2,
            max_iter=2,
            graph_learn_num_pers=2,
            feat_adj_dropout=0.0,
            smoothness_ratio=0.2,
            paper_square_max_nodes=10,
        )
        model = FairIDGL(self.n, 3, 2, self.entropy, self.sensitive, conf, "cpu")
        model.train()
        model.set_stage("backbone")
        output, _, _ = model(self.x, self.adj)
        regularization = model.get_iter_loss()
        self.assertGreater(float(regularization.detach()), 0.0)
        (output.sum() + regularization).backward()
        self.assertTrue(any(p.grad is not None for p in model.graph_parameters()))
        model.zero_grad(set_to_none=True)
        self.assert_square_freeze(model)
        with self.assertRaisesRegex(ValueError, "paper_square_max_nodes"):
            FairIDGL(
                self.n, 3, 2, self.entropy, self.sensitive,
                dict(conf, paper_square_max_nodes=5), "cpu",
            )

    def test_sublime_gcl_update_bootstrap_and_freeze(self):
        conf = dict(
            self.base,
            sublime_max_dense=10,
            type_learner="mlp",
            k=2,
            n_embed=4,
            n_proj=2,
            n_layers=2,
            n_layers_cls=2,
            dropout_adj=0.0,
            dropout_cls=0.0,
            dropedge_cls=0.0,
            maskfeat_rate_anchor=0.0,
            maskfeat_rate_learner=0.0,
            contrast_batch_size=0,
            contrastive_temperature=0.2,
            sublime_bootstrap_interval=1,
            sublime_bootstrap_tau=0.5,
        )
        model = FairSUBLIME(self.n, 3, 2, self.entropy, self.sensitive, conf, "cpu")
        # Avoid a degenerate test fixture in which every first projection-head
        # preactivation is negative and ReLU collapses all six node embeddings
        # to the final bias. This changes only the synthetic test initialization,
        # not the SUBLIME implementation or its contrastive objective.
        with torch.no_grad():
            model.sublime.model.encoder.proj_head[0].bias.fill_(1.0)
        model.train()
        model.set_stage("backbone")
        loss = model.compute_contrastive_loss(self.x, self.adj)
        self.assertTrue(torch.isfinite(loss))
        parameters = list(model.graph_parameters()) + list(model.contrastive_parameters())
        optimizer = torch.optim.SGD(parameters, lr=0.01)
        before = [parameter.detach().clone() for parameter in parameters]
        optimizer.zero_grad()
        loss.backward()
        self.assertTrue(any(
            p.grad is not None and bool(torch.count_nonzero(p.grad))
            for p in model.graph_parameters()
        ))
        self.assertTrue(any(
            p.grad is not None and bool(torch.count_nonzero(p.grad))
            for p in model.contrastive_parameters()
        ))
        optimizer.step()
        model.maybe_bootstrap(0)
        self.assertTrue(any(
            not torch.equal(previous, parameter.detach())
            for previous, parameter in zip(before, parameters)
        ))
        model.zero_grad(set_to_none=True)
        self.assert_square_freeze(model)

    def test_sublime_fgp_activation_allowlist(self):
        default = SUBLIMEFGP(3)
        configured = SUBLIMEFGP(3, nonlinear="elu_plus_one")
        configured.load_state_dict(default.state_dict())
        torch.testing.assert_close(default(), configured())
        for invalid in (
            "relu",
            "lambda adj: adj",
            "__import__('os').system('true')",
        ):
            with self.subTest(nonlinear=invalid):
                with self.assertRaisesRegex(ValueError, "Unsupported FGP nonlinear"):
                    SUBLIMEFGP(3, nonlinear=invalid)


if __name__ == "__main__":
    unittest.main(verbosity=2)
