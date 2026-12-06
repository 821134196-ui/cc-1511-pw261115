"""Core determinism: canonical digests, shard fingerprints, model math."""

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pointwise.canon import digest  # noqa: E402
from pointwise.data import (  # noqa: E402
    build_dataset,
    fingerprint_shard,
    shard_assignment_permutation,
    split_shards,
)
from pointwise.model import (  # noqa: E402
    ModelSpec,
    compute_shard_contribution,
    init_params,
    mse_loss,
    reduce_contributions,
    reference_round,
)


class TestCanonAndData(unittest.TestCase):
    def test_canonical_digest_order_independent(self):
        self.assertEqual(digest({"a": 1, "b": 2}), digest({"b": 2, "a": 1}))
        self.assertNotEqual(digest({"a": 1}), digest({"a": 2}))

    def test_dataset_and_shard_fingerprints_stable(self):
        d1 = build_dataset(64, 4, seed=7)
        d2 = build_dataset(64, 4, seed=7)
        self.assertEqual(d1, d2)
        self.assertEqual(digest(d1), digest(d2))
        shards = split_shards(d1, 4)
        self.assertEqual([s.n_samples for s in shards], [16, 16, 16, 16])
        for s in shards:
            self.assertEqual(s.fingerprint, fingerprint_shard(s.shard_id, s.samples))
        # Different content -> different fingerprint.
        other = split_shards(build_dataset(64, 4, seed=8), 4)
        self.assertNotEqual(shards[0].fingerprint, other[0].fingerprint)

    def test_permutation_deterministic_and_switches(self):
        p1a = shard_assignment_permutation(1, 4, 4, seed=1)
        p1b = shard_assignment_permutation(1, 4, 4, seed=1)
        self.assertEqual(p1a, p1b)
        self.assertEqual(sorted(p1a), [0, 1, 2, 3])
        # With the drill's production seed, round 2's worker->shard mapping
        # differs from round 1 (shard switching is real, not cosmetic).
        drill_seed = 26111511
        perms = [shard_assignment_permutation(s, 4, 4, seed=drill_seed) for s in range(1, 6)]
        self.assertEqual(perms[0], shard_assignment_permutation(1, 4, 4, seed=drill_seed))
        self.assertNotEqual(perms[0], perms[1])
        self.assertGreater(len({tuple(p) for p in perms}), 2)


class TestModelMath(unittest.TestCase):
    def setUp(self):
        self.spec = ModelSpec(n_features=4, lr=0.05)
        self.params = init_params(self.spec, seed=42)
        self.samples = build_dataset(128, 4, seed=26111511)
        self.shards = split_shards(self.samples, 4)

    def test_shard_reduction_equals_pooled_gradient(self):
        # Chunked sum-gradient + sample-weighted reduction must equal the
        # single-process whole-dataset contribution up to floating order.
        contribs = [compute_shard_contribution(self.params, s.samples) for s in self.shards]
        new_params, mean_grad, total_n = reduce_contributions(
            self.params, contribs, lr=self.spec.lr
        )
        pooled = compute_shard_contribution(self.params, self.samples)
        expected_grad = [g / len(self.samples) for g in pooled["sum_grad"]]
        self.assertEqual(total_n, 128)
        for a, b in zip(mean_grad, expected_grad):
            self.assertAlmostEqual(a, b, places=12)
        expected_params = [p - self.spec.lr * g for p, g in zip(self.params, expected_grad)]
        for a, b in zip(new_params, expected_params):
            self.assertAlmostEqual(a, b, places=12)

    def test_reference_round_matches_reducer(self):
        ref = reference_round(self.params, self.samples, self.spec)
        contrib = compute_shard_contribution(self.params, self.samples)
        reduced, _, _ = reduce_contributions(self.params, [contrib], lr=self.spec.lr)
        self.assertEqual(ref, reduced)

    def test_training_reduces_loss(self):
        params = self.params
        losses = [mse_loss(params, self.samples)]
        for _ in range(6):
            params = reference_round(params, self.samples, self.spec)
            losses.append(mse_loss(params, self.samples))
        self.assertLess(losses[-1], losses[0])
        self.assertTrue(all(math.isfinite(v) for v in params))


if __name__ == "__main__":
    unittest.main()
