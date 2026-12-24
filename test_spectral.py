"""Small deterministic checks. No model, corpus or network access required."""

import unittest
import numpy as np
from spectral import _energy, _stft, _weights, absolute_codes, relative_codes, reconstruct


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

    def _target(self, codes):
        weights = _weights(16)
        gains = (codes.astype(np.float64) - 8) * 3
        return weights, gains, _energy(_stft(self.carrier), weights) * 10 ** (gains / 10)

    @staticmethod
    def _residual_rms_db(energy, target):
        return float(np.sqrt(np.mean((10 * np.log10(energy / target)) ** 2)))

    def test_r4_reduces_band_residual(self):
        # The paper's mechanism: extra updates move band energies toward target,
        # both inside the spectrum and after synthesis plus re-analysis.
        codes = relative_codes(self.observed, self.carrier)
        weights, gains, target = self._target(codes)
        spectrum = _stft(self.carrier) * 10 ** ((gains @ weights.T) / 20)
        internal_one = self._residual_rms_db(_energy(spectrum, weights), target)
        for _ in range(3):
            log_ratio = np.log(
                np.maximum(target, 1e-18)
                / np.maximum(_energy(spectrum, weights), 1e-18)
            )
            spectrum = spectrum * np.exp(0.5 * (log_ratio @ weights.T))
        internal_four = self._residual_rms_db(_energy(spectrum, weights), target)
        self.assertLess(internal_four, internal_one)

        waveform_one = self._residual_rms_db(
            _energy(_stft(reconstruct(self.carrier, codes, passes=1)), weights), target
        )
        waveform_four = self._residual_rms_db(
            _energy(_stft(reconstruct(self.carrier, codes, passes=4)), weights), target
        )
        self.assertLess(waveform_four, waveform_one)

    def test_relative_scale_invariance(self):
        # Relative codes encode spectral shape only, and reconstruction scales
        # with the carrier.
        codes = relative_codes(self.observed, self.carrier)
        np.testing.assert_array_equal(
            relative_codes(self.observed * 100, self.carrier * 0.01), codes
        )
        np.testing.assert_allclose(
            reconstruct(self.carrier * 1000, codes, passes=4),
            1000 * reconstruct(self.carrier, codes, passes=4),
            rtol=1e-5,
            atol=1e-3,
        )

    def test_absolute_16_bands(self):
        codes = absolute_codes(self.observed, bands=16)
        self.assertEqual(codes.shape, (150, 16))
        self.assertEqual(codes.size // 2 + 4, 1204)
        y = reconstruct(self.carrier, codes, absolute=True)
        self.assertAlmostEqual(float(np.max(np.abs(y))), 1)
        np.testing.assert_array_equal(
            y, reconstruct(self.carrier, codes, absolute=True)
        )
        one = reconstruct(self.carrier, codes, passes=1, absolute=True)
        self.assertGreater(np.linalg.norm(one - y), 0)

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
