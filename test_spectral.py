"""Small deterministic checks. No model, corpus or network access required."""

import unittest
import numpy as np
from spectral import absolute_codes, relative_codes, reconstruct


class TestCorrections(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(19)
        self.carrier = rng.normal(size=48000)
        self.observed = np.convolve(self.carrier, [0.45, 0.5, 0.05], mode="same")

    def test_zero_gain(self):
        q = relative_codes(self.carrier, self.carrier)
        np.testing.assert_array_equal(q, 8)
        for n in (1, 4):
            np.testing.assert_allclose(
                reconstruct(self.carrier, q, passes=n), self.carrier, atol=4e-7
            )

    def test_shared_packet(self):
        q = relative_codes(self.observed, self.carrier)
        saved = q.copy()
        self.assertEqual(q.size // 2 + 4, 1204)
        one = reconstruct(self.carrier, q, passes=1)
        four = reconstruct(self.carrier, q, passes=4)
        self.assertTrue(np.isfinite(four).all())
        self.assertGreater(np.linalg.norm(one - four), 0)
        np.testing.assert_array_equal(q, saved)

    def test_absolute_levels(self):
        q = absolute_codes(self.observed)
        self.assertEqual(q.size // 2 + 4, 3604)
        y = reconstruct(self.carrier, q, absolute=True)
        self.assertAlmostEqual(float(np.max(np.abs(y))), 1)
        np.testing.assert_array_equal(y, reconstruct(self.carrier, q, absolute=True))

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            relative_codes(np.zeros(48000), self.carrier)
        for q in [
            np.zeros((150, 16)),
            np.full((150, 16), 16),
            np.zeros((150, 48), int),
        ]:
            with self.assertRaises(ValueError):
                reconstruct(self.carrier, q)


if __name__ == "__main__":
    unittest.main()
