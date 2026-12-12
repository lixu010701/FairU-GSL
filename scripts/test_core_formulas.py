#!/usr/bin/env python3
"""Small runtime checks for the paper's core FairU-GSL equations.

The artifact validator is intentionally dependency-free, while these checks
exercise tensor arithmetic when PyTorch is available.  They are kept separate
so a release can run the static audit on a machine without CUDA/PyTorch and
still provide one copy-paste command for a complete environment.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))
PROGNN_ROOT = REPO_ROOT / "models" / "PROGNN"
if str(PROGNN_ROOT) not in sys.path:
    sys.path.insert(0, str(PROGNN_ROOT))

try:
    import torch
except ImportError:  # pragma: no cover - exercised on minimal audit images
    torch = None


@unittest.skipIf(torch is None, "PyTorch is not installed")
class PaperFormulaTests(unittest.TestCase):
    def test_paper_normalization_adds_identity_dense(self):
        from gcn import normalize_adj, normalize_paper_adj

        adjacency = torch.tensor([[0.0, 2.0], [2.0, 0.0]])
        expected_paper = torch.tensor([[1.0 / 3.0, 2.0 / 3.0],
                                       [2.0 / 3.0, 1.0 / 3.0]])
        torch.testing.assert_close(normalize_paper_adj(adjacency), expected_paper)

        # The compatibility helper deliberately retains the historical no-loop
        # behavior unless its keyword is explicitly requested.
        expected_legacy = torch.tensor([[0.0, 1.0], [1.0, 0.0]])
        torch.testing.assert_close(normalize_adj(adjacency), expected_legacy)
        torch.testing.assert_close(
            normalize_adj(adjacency, add_self_loops=True), expected_paper
        )

    def test_paper_normalization_adds_identity_sparse(self):
        from gcn import normalize_paper_adj, normalize_paper_adj_sparse

        adjacency = torch.tensor([[0.0, 2.0], [2.0, 0.0]]).to_sparse()
        expected = torch.tensor([[1.0 / 3.0, 2.0 / 3.0],
                                 [2.0 / 3.0, 1.0 / 3.0]])
        normalized = normalize_paper_adj_sparse(adjacency)
        self.assertTrue(normalized.is_sparse)
        torch.testing.assert_close(normalized.to_dense(), expected)
        torch.testing.assert_close(normalize_paper_adj(adjacency).to_dense(), expected)

    def test_sparse_and_dense_frobenius_use_union_support(self):
        from fairness_loss import FairnessLoss

        refined = torch.tensor([[1.0, 0.0], [0.0, 3.0]], requires_grad=True)
        # The observed support is disjoint from one refined entry.  A direct
        # sparse subtraction implementation has historically mishandled this
        # case on some PyTorch versions.
        observed = torch.tensor([[0.0, 2.0], [0.0, 0.0]]).to_sparse()
        loss = FairnessLoss(alpha_struct=1.0).compute_structure_loss(
            refined, observed
        )
        self.assertAlmostEqual(float(loss.detach()), 1.0 + 4.0 + 9.0, places=6)
        loss.backward()
        # Dense autograd also differentiates the observed-only entry (0, 1),
        # whose refined value is implicitly zero in the cross term.
        torch.testing.assert_close(refined.grad, torch.tensor([[2.0, -4.0],
                                                                [0.0, 6.0]]))

        sparse_refined = refined.detach().to_sparse().requires_grad_(True)
        dense_observed = observed.to_dense()
        sparse_loss = FairnessLoss(alpha_struct=1.0).compute_structure_loss(
            sparse_refined, dense_observed
        )
        self.assertAlmostEqual(float(sparse_loss.detach()), float(loss.detach()), places=6)
        sparse_loss.backward()
        torch.testing.assert_close(
            sparse_refined.grad.to_dense(),
            torch.tensor([[2.0, 0.0], [0.0, 6.0]]),
        )

    def test_sparse_sparse_frobenius_handles_duplicate_and_disjoint_entries(self):
        from fairness_loss import FairnessLoss

        refined_indices = torch.tensor([[0, 1], [1, 0]])
        refined_values = torch.tensor([2.0, 4.0], requires_grad=True)
        observed_indices = torch.tensor([[0], [0]])
        observed_values = torch.tensor([3.0])
        refined = torch.sparse_coo_tensor(
            refined_indices, refined_values, (2, 2)
        ).coalesce()
        observed = torch.sparse_coo_tensor(
            observed_indices, observed_values, (2, 2)
        ).coalesce()
        loss = FairnessLoss(alpha_struct=1.0).compute_structure_loss(
            refined, observed
        )
        # (0-3)^2 + 2^2 + 4^2 = 29; (1,1) is implicit zero in observed.
        self.assertAlmostEqual(float(loss.detach()), 29.0, places=6)
        loss.backward()
        torch.testing.assert_close(refined_values.grad, torch.tensor([4.0, 8.0]))

    def test_fairness_surrogates_and_sigmoid_curriculum(self):
        from fairness_loss import FairnessLoss

        logits = torch.tensor([[2.0, 0.0], [0.0, 2.0],
                               [1.0, 1.0], [1.0, 1.0]])
        sensitive = torch.tensor([0, 1, 0, 1])
        labels = torch.tensor([1, 1, 0, 0])
        mask = torch.ones(4, dtype=torch.bool)
        objective = FairnessLoss(
            alpha_sp=1.0, alpha_eo=1.0, alpha_struct=0.0,
            alpha_max=2.0, total_epochs=10,
            curriculum_kappa=10.0, curriculum_t0=0.5,
        )
        positive = torch.softmax(logits, dim=1)[:, 1]
        expected_sp = abs(float(positive[[0, 2]].mean() - positive[[1, 3]].mean()))
        expected_eo = abs(float(positive[0] - positive[1]))
        self.assertAlmostEqual(
            float(objective.compute_sp_loss(logits, sensitive, mask)),
            expected_sp, places=6
        )
        self.assertAlmostEqual(
            float(objective.compute_eo_loss(logits, sensitive, labels, mask)),
            expected_eo, places=6
        )
        midpoint = objective.get_alpha(5)
        self.assertAlmostEqual(midpoint, 1.0, places=5)
        self.assertGreater(objective.get_alpha(9), midpoint)
        strict_objective = FairnessLoss(
            alpha_max=2.0, total_epochs=10, curriculum_kappa=10.0,
            curriculum_t0=0.5, paper_epoch_indexing=True,
        )
        expected_first = 2.0 / (1.0 + math.exp(5.0 - 1.0))
        self.assertAlmostEqual(strict_objective.get_alpha(0), expected_first, places=6)
        expected_last = 2.0 / (1.0 + math.exp(-5.0))
        self.assertAlmostEqual(strict_objective.get_alpha(9), expected_last, places=6)

    def test_binary_auc_uses_softmax_equivalent_margin(self):
        from fairness_utils import compute_fairness_metrics

        # Positive-class logits alone rank these rows as 5 > 1 and produce AUC=0.
        # The binary margin and softmax positive-class probability both give AUC=1.
        logits = torch.tensor([[6.0, 5.0], [0.0, 1.0]])
        labels = torch.tensor([0, 1])
        sensitive = torch.tensor([0, 1])
        metrics = compute_fairness_metrics(logits, labels, sensitive)
        self.assertAlmostEqual(metrics["auc"], 100.0, places=6)
        self.assertAlmostEqual(metrics["acc"], 100.0, places=6)

    def test_single_class_auc_is_nan_with_diagnostic_warning(self):
        from fairness_utils import compute_fairness_metrics

        logits = torch.tensor([[0.0, 1.0], [0.0, 2.0]])
        labels = torch.zeros(2, dtype=torch.long)
        sensitive = torch.tensor([0, 1])
        with self.assertWarnsRegex(RuntimeWarning, r"size=2.*labels="):
            metrics = compute_fairness_metrics(logits, labels, sensitive)
        self.assertTrue(math.isnan(metrics["auc"]))

    @staticmethod
    def _sfs_conf(scope):
        return {
            "init_value": 0.5,
            "entropy_runs": 3,
            "delta_eps": 0.0,
            "use_phi": False,
            "use_sfs": True,
            "sfs_scope": scope,
        }

    def test_sfs_scope_dense_and_sparse_and_eval_determinism(self):
        from FairUnGSLmodule import FairSparseUnGSL, FairUnGSL

        sensitive = torch.tensor([0, 0, 1])
        entropy = torch.full((3,), -math.log(0.2))
        indices = torch.tensor([[0, 0, 1, 2], [0, 1, 0, 0]])
        dense = torch.sparse_coo_tensor(indices, torch.ones(4), (3, 3)).to_dense()
        sparse = dense.to_sparse().coalesce()
        for layout, adjacency, module_class in (
            ("dense", dense, FairUnGSL),
            ("sparse", sparse, FairSparseUnGSL),
        ):
            for scope in ("same", "all"):
                with self.subTest(layout=layout, scope=scope):
                    module = module_class(
                        3, entropy, sensitive, self._sfs_conf(scope), "cpu"
                    )
                    module.train()
                    with patch(
                        "torch.bernoulli",
                        side_effect=lambda probability: torch.ones_like(probability),
                    ):
                        refined = module(adjacency)
                    diagnostics = module.last_diagnostics
                    edge_indices = diagnostics["indices"]
                    cross = (
                        sensitive[edge_indices[0]] != sensitive[edge_indices[1]]
                    )
                    expected_cross = 1.0 if scope == "all" else 0.1
                    torch.testing.assert_close(
                        diagnostics["q_train"][~cross],
                        torch.ones(int((~cross).sum())),
                    )
                    torch.testing.assert_close(
                        diagnostics["q_train"][cross],
                        torch.full((int(cross.sum()),), expected_cross),
                    )
                    refined_dense = refined.to_dense() if refined.is_sparse else refined
                    torch.testing.assert_close(
                        refined_dense[edge_indices[0], edge_indices[1]],
                        diagnostics["q_train"],
                    )

                    module.eval()
                    first = module(adjacency)
                    first_q = module.last_diagnostics["q_train"].clone()
                    second = module(adjacency)
                    torch.testing.assert_close(
                        first_q, module.last_diagnostics["q_tilde"]
                    )
                    torch.testing.assert_close(first, second)

    def test_sfs_scope_anchor_and_eval_determinism(self):
        from FairUnGSLmodule import FairAnchorUnGSL

        sensitive = torch.tensor([0, 0, 1])
        entropy = torch.full((3,), -math.log(0.2))
        anchor_nodes = torch.tensor([0, 2])
        adjacency = torch.ones(3, 2)
        cross = sensitive.view(-1, 1) != sensitive[anchor_nodes].view(1, -1)
        for scope in ("same", "all"):
            with self.subTest(scope=scope):
                module = FairAnchorUnGSL(
                    3, entropy, sensitive, self._sfs_conf(scope), "cpu"
                )
                module.train()
                with patch(
                    "torch.bernoulli",
                    side_effect=lambda probability: torch.ones_like(probability),
                ):
                    refined = module(adjacency, anchor_nodes)
                q_train = module.last_diagnostics["q_train"]
                expected_cross = 1.0 if scope == "all" else 0.1
                torch.testing.assert_close(q_train[~cross], torch.ones(int((~cross).sum())))
                torch.testing.assert_close(
                    q_train[cross], torch.full((int(cross.sum()),), expected_cross)
                )
                torch.testing.assert_close(refined, q_train)

                module.eval()
                module(adjacency, anchor_nodes)
                torch.testing.assert_close(
                    module.last_diagnostics["q_train"],
                    module.last_diagnostics["q_tilde"],
                )

    def test_label_ratio_uses_fixed_reference_group_h(self):
        from measure_utils import apply_minority_label_ratio, select_high_entropy_group

        entropy = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.1, 0.2, 0.1, 0.2])
        sensitive = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
        labels = torch.tensor([0, 0, 1, 1, 0, 1, 0, 1])
        idx_train = torch.arange(8)
        high_group, means = select_high_entropy_group(entropy, sensitive)
        self.assertEqual(high_group, 0)
        self.assertAlmostEqual(means[0], 0.75)
        reduced, info = apply_minority_label_ratio(
            idx_train, sensitive, labels, 0.5, 7, target_group=high_group
        )
        self.assertEqual(info["other_group_ell"], 1)
        self.assertEqual(info["unchanged_ell_indices"], [4, 5, 6, 7])
        self.assertEqual(info["n_train_h_kept"], 2)  # one per present class
        self.assertEqual(info["n_train_h_dropped"], 2)
        self.assertEqual(info["resulting_train_indices"][-4:], [4, 5, 6, 7])
        self.assertEqual(len(reduced), 6)
        with self.assertRaisesRegex(ValueError, "do not default to g=1"):
            apply_minority_label_ratio(
                idx_train, sensitive, labels, 0.5, 7, target_group=None
            )

    def test_gate_metrics_use_states_not_final_weights(self):
        from measure_utils import extract_gate_metrics

        diagnostics = {
            "indices": torch.tensor([[0, 1, 2], [1, 2, 0]]),
            "represented_nonzero": torch.ones(3, dtype=torch.bool),
            "gate_floor": torch.tensor([True, False, True]),
            "gate_pass": torch.tensor([False, True, False]),
        }
        sensitive = torch.tensor([0, 0, 1])
        result = extract_gate_metrics(diagnostics, sensitive)
        self.assertAlmostEqual(result["suppression_rate_cross"], 0.5)
        self.assertAlmostEqual(result["pass_rate_cross"], 0.5)
        self.assertAlmostEqual(result["suppression_rate_majmaj"], 1.0)

    def test_message_flow_uses_normalized_recipient_messages(self):
        from gcn import normalize_paper_adj
        from measure_utils import extract_message_flow_metrics

        refined = torch.tensor([[0.0, 2.0], [2.0, 0.0]])
        sensitive = torch.tensor([0, 1])
        result = extract_message_flow_metrics(
            normalize_paper_adj(refined), sensitive
        )
        self.assertAlmostEqual(result["cross_group_message_share"], 2.0 / 3.0)
        self.assertAlmostEqual(result["cross_group_message_percent"], 200.0 / 3.0)
        self.assertEqual(result["n_message_recipients"], 2)

    def test_significance_requires_matched_seed_schedules(self):
        from analyze_table3 import paired_changes

        records = []
        for pair in ("d1__GRCN", "d2__GRCN"):
            for method in ("ungsl", "fairu"):
                for metric in ("acc", "auc", "f1", "sp", "eo"):
                    for seed in (42, 43):
                        records.append({
                            "pair": pair, "dataset": pair[:2], "backbone": "GRCN",
                            "method": method, "metric": metric, "seed": seed,
                            "value": 1.0 if method == "fairu" else 0.5,
                        })
        changes, audit = paired_changes(records, 2, expected_seeds=2)
        self.assertEqual(audit["pairs"], 2)
        self.assertEqual(audit["preaggregated_group_count"], 0)
        self.assertEqual(changes["sp"], [-0.5, -0.5])
        incomplete = [row for row in records if not (
            row["pair"] == "d1__GRCN" and row["method"] == "fairu"
            and row["metric"] == "acc" and row["seed"] == 43
        )]
        with self.assertRaisesRegex(ValueError, "expected 2"):
            paired_changes(incomplete, 2, expected_seeds=2)

    def test_graph_export_never_replaces_square_fairu_with_raw_anchor(self):
        from export_graph import _anchor_to_dense, _native_anchor

        class Dummy:
            pass

        model = Dummy()
        raw_anchor = torch.tensor([[1.0, 0.0], [0.0, 2.0], [1.0, 1.0]])
        model._last_node_anchor_adj = raw_anchor
        refined_square = torch.full((3, 3), 0.25)
        self.assertIsNone(_native_anchor(model, refined_square))
        self.assertIs(_native_anchor(model, raw_anchor), raw_anchor)
        induced = _anchor_to_dense(raw_anchor)
        self.assertEqual(tuple(induced.shape), (3, 3))
        self.assertTrue(bool(torch.isfinite(induced).all()))
        self.assertTrue(bool((induced >= 0).all()))

    def test_prognn_smoothness_matches_explicit_laplacian_and_gradient(self):
        from fair_prognn import smoothness_loss, symmetrize

        x_new = torch.tensor(
            [[1.0, 2.0], [0.5, -1.0], [3.0, 0.0]], requires_grad=True
        )
        adj_new = torch.tensor(
            [[0.0, 2.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            requires_grad=True,
        )
        x_old = x_new.detach().clone().requires_grad_(True)
        adj_old = adj_new.detach().clone().requires_grad_(True)

        adj_sym = symmetrize(adj_old)
        degree = adj_sym.sum(1)
        d_inv_sqrt = torch.where(
            degree > 0, degree.pow(-0.5), torch.zeros_like(degree)
        )
        normalized = d_inv_sqrt[:, None] * adj_sym * d_inv_sqrt[None, :]
        laplacian = torch.eye(3) - normalized
        expected = torch.trace(x_old.t() @ laplacian @ x_old)
        observed = smoothness_loss(x_new, adj_new)
        torch.testing.assert_close(observed, expected)
        observed.backward()
        expected.backward()
        torch.testing.assert_close(x_new.grad, x_old.grad)
        torch.testing.assert_close(adj_new.grad, adj_old.grad)


def main() -> int:
    if torch is None:
        print("SKIP: PyTorch is not installed; static artifact checks remain available.")
        return 0
    result = unittest.TextTestRunner(verbosity=2).run(
        unittest.defaultTestLoader.loadTestsFromTestCase(PaperFormulaTests)
    )
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
