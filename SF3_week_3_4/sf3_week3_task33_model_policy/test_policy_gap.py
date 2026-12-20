"""Numerical and input checks for the saved Task 3.3 comparison."""

import math
import unittest

import policy_gap as pg


class PolicyGapTests(unittest.TestCase):
    def setUp(self):
        self.rows = pg.read_rows(pg.LOGS / pg.TRACE)
        self.scores = pg.read_rows(pg.LOGS / pg.SCORES)

    def test_force_penalty(self):
        self.assertEqual(pg.effort(0), 0)
        self.assertAlmostEqual(pg.effort(-20), 0.002 * math.tanh(1) ** 2)
        self.assertAlmostEqual(pg.effort(-20), pg.effort(20))
        self.assertLess(pg.effort(20), 0.002)

    def test_recover_and_compare(self):
        a, b, gap = pg.compare(self.rows, self.scores[::-1])
        self.assertLess(gap[0], 0)
        self.assertGreater(gap[1], 0)
        self.assertAlmostEqual(gap[9] / gap[-1], 0.982382830315)
        self.assertAlmostEqual(gap[-1], math.fsum(a) - math.fsum(b))
        self.assertGreater(max(gap), gap[-1])

    def test_missing_step(self):
        with self.assertRaisesRegex(ValueError, "full"):
            pg.compare(self.rows[:-1], self.scores)

    def test_disordered_time(self):
        self.rows[3], self.rows[4] = self.rows[4], self.rows[3]
        with self.assertRaisesRegex(ValueError, "time"):
            pg.compare(self.rows, self.scores)

    def test_duplicate_policy(self):
        with self.assertRaisesRegex(ValueError, "per policy"):
            pg.compare(self.rows, self.scores[:1] * 2)

    def test_invalid_control(self):
        self.rows[0]["u_true_optimised"] = "nan"
        with self.assertRaisesRegex(ValueError, "command"):
            pg.compare(self.rows, self.scores)

    def test_missing_effort_changes_the_mean(self):
        for row in self.rows:
            row["u_model_optimised"] = "0"
        with self.assertRaisesRegex(ValueError, "true_loss_short"):
            pg.compare(self.rows, self.scores)

    def test_bad_long_summary(self):
        self.scores[0]["true_loss_long"] = "0"
        with self.assertRaisesRegex(ValueError, "true_loss_long"):
            pg.compare(self.rows, self.scores)


if __name__ == "__main__":
    unittest.main()
