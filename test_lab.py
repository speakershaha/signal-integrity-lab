"""Functional regressions and intentional counterexamples for the two rules."""

import unittest
from unittest.mock import patch

import numpy as np

from lab import METHODS, compare, example, records
from locator import Decision, locate


def invalid_inputs():
    f, ref, response = example()
    for column in range(3):
        bad = [np.nan, np.inf, -np.inf]
        if column:
            bad.extend([complex(0, np.nan), complex(0, np.inf)])
        for value in bad:
            args = [f.copy(), ref.copy(), response.copy()]
            args[column][10] = value
            yield args
        vector = (f, ref, response)[column]
        for changed in (vector[:-1], np.r_[vector, vector[-1]], vector[:, None],
                        vector[0], vector[:0], np.ma.array(vector, mask=True),
                        vector.astype(object), None):
            args = [f, ref, response]
            args[column] = changed
            yield args

    for n in (0, 1, 199, 201, 300, 499):
        yield f[:n], ref[:n], response[:n]
    for grid in (f[::-1], f * 1e9, f * 1.01, f - 0.01, f + 0.001, f.astype(complex),
                 np.r_[f[:10], f[9], f[11:]], np.r_[f[:10], f[10] + 1e-7, f[11:]]):
        yield grid, ref, response
    for column in (1, 2):
        for changed in (np.zeros_like(response), np.full_like(response, 0.1 + 0.2j),
                        np.r_[0.2 + 0.1j, response[1:] * 0], response.real,
                        response.real.astype(complex), 1j * response.imag, response * 1e300):
            args = [f, ref, response]
            args[column] = changed
            yield args


class LocatorTests(unittest.TestCase):
    def test_normal_and_low_signal(self):
        for band in (2, 5):
            f, ref, response = example(band)
            for rule in METHODS:
                result = locate(f, ref, response, rule)
                self.assertEqual(result.status, "report")
                self.assertAlmostEqual(result.delay_ps, 1700 - 400, places=8)
                weak = locate(f, ref, response * 1e-8, rule)
                self.assertEqual((weak.status, weak.delay_ps), ("low_signal", None))

    def test_nonfinite_and_duplicate_grid(self):
        for fault in ("nan", "grid"):
            self.assertEqual(locate(*example(fault=fault)), Decision("invalid_input"))

    def test_invalid_vectors_and_method(self):
        cases = list(invalid_inputs())
        self.assertEqual(len(cases), 65)
        for i, args in enumerate(cases):
            for rule in METHODS:
                with self.subTest(case=i, rule=rule):
                    self.assertEqual(locate(*args, rule), Decision("invalid_input"))
        self.assertEqual(locate(*example(), "unknown"), Decision("invalid_input"))

    def test_nonfinite_fit_cannot_report(self):
        for i in range(5):
            for value in (np.nan, np.inf, -np.inf):
                fit = [400, 1700, 10, 0.1, 0.5]
                fit[i] = value
                with patch("locator._fit", return_value=fit):
                    for rule in METHODS:
                        self.assertEqual(locate(*example(), rule), Decision("invalid_input"))

    def test_unresolved_pair_is_a_known_failure(self):
        missed = locate(*example(5, 35))
        self.assertEqual(missed.status, "report")
        self.assertAlmostEqual(missed.delay_ps, 1315.807174385277, places=7)
        self.assertAlmostEqual(missed.residual_sigma, 2.994256459772026, places=7)
        self.assertTrue(1300 < missed.delay_ps < 1335)

    def test_bandwidth_changes_the_decision(self):
        clear = locate(*example(5, 64))
        self.assertEqual((clear.status, clear.delay_ps), ("ambiguous", None))
        self.assertEqual(locate(*example(5, 64), "ratio").status, "report")
        narrow = locate(*example(2, 64))
        self.assertAlmostEqual(narrow.delay_ps, 1328.993910337045, places=7)

    def test_failure_examples_in_noisy_records(self):
        failures = {(5, "empty", 36): 2821.90807433378,
                    (2, "weak", 21): 1942.8046176341084}
        for key, _, signals in records():
            if key in failures:
                self.assertAlmostEqual(locate(*signals).delay_ps, failures.pop(key), places=7)
        self.assertFalse(failures)

    def test_paired_regression(self):
        scores = compare()
        for rule, counts, mae, pairs, empty, no_pairs in (
            ("ratio", (119, 5, 36, 81, 239, 466), 6.121122879, 81, 0, 61),
            ("residual", (122, 5, 33, 1, 319, 63), 6.187153734, 0, 1, 63),
        ):
            s = scores[rule]
            total = s["all"]
            actual = (total.hits, total.wrong, total.rejected, total.false,
                      total.withheld, total.cost)
            self.assertEqual(actual, counts)
            self.assertAlmostEqual(total.mae, mae, places=7)
            self.assertEqual(s["close"].false + s["far"].false, pairs)
            self.assertEqual(s["empty"].false, empty)
            self.assertEqual(s["no_ref"].withheld, 80)
            self.assertEqual(total.cost - s["close"].cost - s["far"].cost, no_pairs)


if __name__ == "__main__":
    unittest.main()
