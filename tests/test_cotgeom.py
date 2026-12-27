import unittest
from fractions import Fraction

from cotgeom.core import (
    CORRECT, INCORRECT, abstention, accuracy_at_prevalence,
    balanced_accuracy_from_dists, brier_score, energy_ba, expected_score,
    factorial_ratio_check, feature_ba, feature_distribution,
    length_mixture_ba, model_identity_ba, params_with_gap, path_prob,
    points, score_distribution, shuffled_score_distribution,
    shuffled_transition_distribution, threshold_ba, transition_counts,
    verifier_success,
)


class TestModel(unittest.TestCase):
    def test_probability_mass_is_one(self):
        self.assertEqual(factorial_ratio_check(6), (Fraction(1), Fraction(1)))

    def test_path_prob_sums_to_one_small(self):
        from itertools import product
        for params in (CORRECT, INCORRECT):
            total = sum(path_prob(p, params) for p in product(range(4), repeat=4))
            self.assertEqual(total, 1)

    def test_transition_counts(self):
        self.assertEqual(transition_counts((0, 0, 2, 1)), (1, 1, 1))
        self.assertEqual(points((0, 1, 2, 3)), [(0, 0), (1, 0), (1, 1), (0, 1), (0, 0)])

    def test_marginals_identical(self):
        # Same length, same first-step distribution, same expected endpoint.
        self.assertEqual(feature_ba(6, "length"), Fraction(1, 2))
        self.assertEqual(feature_ba(6, "first_step"), Fraction(1, 2))
        for params in (CORRECT, INCORRECT):
            dist = feature_distribution(6, "endpoint", params)
            self.assertEqual(sum(x * p for (x, y), p in dist.items()), 0)
            self.assertEqual(sum(y * p for (x, y), p in dist.items()), 0)

    def test_null_features_exactly_chance(self):
        for feature in ("energy", "turns"):
            self.assertEqual(feature_ba(6, feature), Fraction(1, 2), feature)

    def test_score_is_sufficient(self):
        self.assertEqual(feature_ba(6, "score"), feature_ba(6, "transition_counts"))
        self.assertEqual(feature_ba(6, "score"), feature_ba(6, "full_sequence"))
        self.assertEqual(feature_ba(6, "score"), feature_ba(6, "geom_plus_score"))

    def test_order_beats_bag(self):
        self.assertGreater(feature_ba(6, "score"), feature_ba(6, "bag_points"))
        self.assertGreater(feature_ba(6, "bag_points"), feature_ba(6, "bag_steps"))
        self.assertEqual(feature_ba(6, "bag_steps"), feature_ba(6, "endpoint"))

    def test_expected_score_antisymmetric(self):
        self.assertEqual(expected_score(6, CORRECT), Fraction(15, 8))
        self.assertEqual(expected_score(6, INCORRECT), Fraction(-15, 8))

    def test_longer_trace_more_signal(self):
        bas = [feature_ba(n, "score") for n in (4, 6, 8)]
        self.assertTrue(bas[0] < bas[1] < bas[2])

    def test_gap_zero_is_chance_and_monotone(self):
        bas = []
        for gap in (Fraction(0), Fraction(1, 8), Fraction(1, 4), Fraction(3, 8)):
            c, i = params_with_gap(gap)
            bas.append(feature_ba(6, "score", c, i))
        self.assertEqual(bas[0], Fraction(1, 2))
        self.assertTrue(all(a < b for a, b in zip(bas, bas[1:])))

    def test_shuffle_destroys_most_signal(self):
        sc = shuffled_score_distribution(6, CORRECT)
        si = shuffled_score_distribution(6, INCORRECT)
        applied = threshold_ba(sc, si)
        retrained = balanced_accuracy_from_dists(
            shuffled_transition_distribution(6, CORRECT),
            shuffled_transition_distribution(6, INCORRECT))
        self.assertLess(applied, feature_ba(6, "score") - Fraction(1, 5))
        # Retraining on shuffled traces cannot beat the bag-of-steps ceiling:
        # a shuffled trace is a noisy function of the bag.
        self.assertLess(retrained, feature_ba(6, "bag_steps"))
        self.assertGreater(applied, Fraction(1, 2))  # bag still leaks

    def test_verifier_beats_majority_and_rho_only_hurts_majority(self):
        for rho in (Fraction(0), Fraction(1, 2), Fraction(1)):
            ver, maj = verifier_success(5, Fraction(1, 2), rho)
            self.assertGreater(ver, maj)
        ver0, maj0 = verifier_success(5, Fraction(1, 2), Fraction(0))
        ver1, maj1 = verifier_success(5, Fraction(1, 2), Fraction(1))
        self.assertEqual(ver0, ver1)          # verifier ignores answer agreement
        self.assertEqual(maj1, Fraction(1, 2))  # all wrong answers agree
        self.assertGreater(maj0, maj1)

    def test_verifier_k1_is_prevalence(self):
        ver, maj = verifier_success(1, Fraction(1, 4), Fraction(1, 2))
        self.assertEqual((ver, maj), (Fraction(1, 4), Fraction(1, 4)))

    def test_ood_reversal_flips_classifier(self):
        c, i = params_with_gap(Fraction(-3, 8))
        ba = threshold_ba(score_distribution(6, c), score_distribution(6, i))
        self.assertEqual(ba, 1 - feature_ba(6, "score"))
        c0, i0 = params_with_gap(Fraction(0))
        self.assertEqual(
            threshold_ba(score_distribution(6, c0), score_distribution(6, i0)),
            Fraction(1, 2))

    def test_identity_confound_inflates_pooled(self):
        out = model_identity_ba()
        self.assertEqual(out["identity_alone"], Fraction(3, 4))
        self.assertGreater(out["score_pooled"], out["within_model_mean"])
        self.assertGreaterEqual(out["score_plus_identity"], out["score_pooled"])

    def test_length_mixture(self):
        lc = {4: Fraction(1, 2), 6: Fraction(1, 3), 8: Fraction(1, 6)}
        li = {4: Fraction(1, 6), 6: Fraction(1, 3), 8: Fraction(1, 2)}
        self.assertEqual(length_mixture_ba(lc, li, "length"), Fraction(2, 3))
        self.assertGreater(length_mixture_ba(lc, li, "both"),
                           length_mixture_ba(lc, li, "score"))
        self.assertGreater(length_mixture_ba(lc, li, "score"),
                           length_mixture_ba(lc, li, "length"))

    def test_brier_ordering(self):
        prev = Fraction(1, 2)
        self.assertEqual(brier_score(6, "length", prev), Fraction(1, 4))
        self.assertLess(brier_score(6, "score", prev),
                        brier_score(6, "bag_points", prev))
        self.assertLess(brier_score(6, "bag_points", prev),
                        brier_score(6, "bag_steps", prev))

    def test_energy_needs_magnitude_signal(self):
        same, joint_same = energy_ba(6, Fraction(1, 4), Fraction(1, 4))
        self.assertEqual(same, Fraction(1, 2))
        self.assertEqual(joint_same, feature_ba(6, "score"))
        diff, joint_diff = energy_ba(6, Fraction(1, 4), Fraction(1, 2))
        self.assertGreater(diff, Fraction(1, 2))
        self.assertGreater(joint_diff, feature_ba(6, "score"))

    def test_abstention_tradeoff(self):
        covs, bas = zip(*(abstention(6, t) for t in range(6)))
        self.assertTrue(all(a > b for a, b in zip(covs, covs[1:])))
        self.assertTrue(all(a < b for a, b in zip(bas, bas[1:])))
        self.assertEqual(covs[0], 1)

    def test_prevalence_threshold(self):
        sign_acc, bayes, majority = accuracy_at_prevalence(6, Fraction(1, 10))
        self.assertLess(sign_acc, majority)   # balanced rule loses to always-wrong
        self.assertGreater(bayes, majority)
        sign_acc, bayes, _ = accuracy_at_prevalence(6, Fraction(1, 2))
        self.assertEqual(sign_acc, bayes)


if __name__ == "__main__":
    unittest.main()
