"""Small deterministic checks for reporting crossed training-seed variation."""
import unittest

from structure_analysis import seed_variation


def row(value):
    return {"contrasts": {"H-D": {"auroc_difference": value},
                          "R-V": {"auroc_difference": -value}},
            "groups": {"V": {"auroc": value, "source_pair_accuracy": value}}}


class SeedVariationTests(unittest.TestCase):
    def test_crossed_axes_remain_separate(self):
        scores = {"A0_195": {"scorer_seeds": {"195": row(0.), "196": row(.2)}},
                  "A0_196": {"scorer_seeds": {"195": row(.4), "196": row(.6)}}}
        result = seed_variation(scores)["A0"]["metrics"]["H-D"]
        self.assertEqual(result["grid_generator_by_scorer"], [[0., .2], [.4, .6]])
        self.assertAlmostEqual(result["mean_over_prescribed_grid"], .3)
        self.assertAlmostEqual(result["generator_sd_of_scorer_means"], .4 / 2**.5)
        self.assertAlmostEqual(result["scorer_sd_within_generator"]["195"], .2 / 2**.5)

    def test_one_generator_is_not_a_seed_variance_estimate(self):
        result = seed_variation({"B1_195": {"scorer_seeds": {"195": row(.1)}}})
        metric = result["B1"]["metrics"]["V_AUROC"]
        self.assertIsNone(metric["generator_sd_of_scorer_means"])
        self.assertIsNone(metric["scorer_sd_within_generator"]["195"])
        self.assertEqual(seed_variation({}), {})

    def test_incomplete_crossed_grid_is_rejected(self):
        with self.assertRaises(AssertionError):
            seed_variation({"A1_195": {"scorer_seeds": {"195": row(.1)}},
                            "A1_196": {"scorer_seeds": {"196": row(.2)}}})


if __name__ == "__main__":
    unittest.main()
