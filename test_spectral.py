"""Small deterministic checks. No model, corpus or network access required."""

import unittest
import numpy as np
from spectral import (
    absolute_codes,
    relative_codes,
    reconstruct,
    _quantize_relative,
    band_error,
)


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

    def test_integer_settings(self):
        q = relative_codes(self.observed, self.carrier)
        for value in (True, False, np.bool_(True), 1.0, 4.0, "4", -1, 5, 0, 13):
            with self.assertRaises(ValueError):
                reconstruct(self.carrier, q, passes=value)
        for bands in (True, 16.0, 48.0, 32):
            with self.assertRaises(ValueError):
                absolute_codes(self.observed, bands)
        with self.assertRaises(ValueError):
            reconstruct(self.carrier, q, absolute=1)
        with self.assertRaises(ValueError):
            reconstruct(self.carrier, q, passes=2, absolute=True)
        with self.assertRaises(ValueError):
            relative_codes(self.observed * 1j, self.carrier)
        self.assertTrue(
            np.isfinite(reconstruct(self.carrier, q, passes=np.int64(4))).all()
        )

    def test_quantization(self):
        db = np.array([-90, -24, -22.5, -21, -1.5, 0, 1.5, 19.5, 21, 90])
        np.testing.assert_array_equal(
            _quantize_relative(db), [0, 0, 0, 1, 8, 8, 8, 14, 15, 15]
        )
        q = relative_codes(self.observed, self.carrier)
        np.testing.assert_array_equal(
            q, relative_codes(self.observed * 1e6, self.carrier * 1e-6)
        )

    def test_absolute_16(self):
        q = absolute_codes(self.observed, 16)
        self.assertEqual(q.shape, (150, 16))
        np.testing.assert_array_equal(q, absolute_codes(2 * self.observed, 16))
        for n in (1, 4):
            a = reconstruct(self.carrier, q, passes=n, absolute=True)
            self.assertAlmostEqual(float(abs(a).max()), 1)
            np.testing.assert_allclose(
                a, reconstruct(self.carrier * 2, q, passes=n, absolute=True)
            )

    def test_waveform_residual_is_not_monotone_in_general(self):
        def error(q, n):
            return band_error(self.carrier, q, reconstruct(self.carrier, q, passes=n))

        q = relative_codes(self.observed, self.carrier)
        self.assertLess(error(q, 4), error(q, 1))
        for n in (2, 3, 6, 8, 12):
            self.assertTrue(np.isfinite(error(q, n)))
        stress = 15 * (np.indices(q.shape).sum(axis=0) % 2)
        self.assertGreater(error(stress, 4), error(stress, 1))


if __name__ == "__main__":
    unittest.main()
