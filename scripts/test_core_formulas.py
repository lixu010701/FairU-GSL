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


REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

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
        self.assertAlmostEqual(float(loss), 1.0 + 4.0 + 9.0, places=6)
        loss.backward()
        torch.testing.assert_close(refined.grad, torch.tensor([[2.0, 0.0],
                                                                [0.0, 6.0]]))

        sparse_refined = refined.detach().to_sparse().requires_grad_(True)
        dense_observed = observed.to_dense()
        sparse_loss = FairnessLoss(alpha_struct=1.0).compute_structure_loss(
            sparse_refined, dense_observed
        )
        self.assertAlmostEqual(float(sparse_loss), float(loss.detach()), places=6)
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
        self.assertAlmostEqual(float(loss), 29.0, places=6)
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
