"""NumPy implementation of the spectral experiments in Sections 2 and 5.

Each input is one 3 s, 16 kHz real waveform. The encoder sees the observed
signal after preprocessing. Only the carrier and the codes enter the decoder.
The arrays below contain unpacked 4-bit indices, not serialized packets.
"""

from numbers import Integral

import numpy as np

HOP = 320
SAMPLES = 48_000
WINDOW = np.sin(np.pi * (np.arange(2 * HOP) + 0.5) / (2 * HOP))


def _stft(signal):
    if np.iscomplexobj(signal):
        raise ValueError("Expected a real waveform")
    y = np.asarray(signal, dtype=np.float64)
    if y.shape != (SAMPLES,) or not np.isfinite(y).all() or not np.any(y):
        raise ValueError("Expected 48,000 finite samples with nonzero energy")
    y = np.pad(y, HOP // 2, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(y, 2 * HOP)[::HOP]
    return np.fft.rfft(frames * WINDOW)


def _synthesize(spectrum):
    frames = np.fft.irfft(spectrum, n=2 * HOP) * WINDOW
    signal = np.zeros(SAMPLES + HOP)
    weight = np.zeros_like(signal)
    for i, frame in enumerate(frames):
        region = slice(i * HOP, (i + 2) * HOP)
        signal[region] += frame
        weight[region] += WINDOW**2
    keep = slice(HOP // 2, -HOP // 2)
    return (signal[keep] / weight[keep]).astype(np.float32)


def _weights(bands):
    if not isinstance(bands, Integral) or bands not in (16, 48):
        raise ValueError("Use 16 or 48 bands")
    centers = np.geomspace(300, 8300, bands) - 300
    hz = np.fft.rfftfreq(2 * HOP, 1 / 16000)
    return np.column_stack([np.interp(hz, centers, v) for v in np.eye(bands)])


def _energy(spectrum, weights):
    return np.abs(spectrum) ** 2 @ weights / weights.sum(axis=0)


def relative_codes(observed, simulated):
    """Equation 1. The same 150 by 16 indices serve both 5B and R4."""
    weights = _weights(16)

    def power(x):
        bins = np.abs(_stft(x)) ** 2
        return (bins / bins.mean()) @ weights

    db = 10 * np.log10((power(observed) + 1e-6) / (power(simulated) + 1e-6))
    return _quantize_relative(db)


def _quantize_relative(db):
    # Round to the nearest 3 dB step (ties to even) before saturating.
    return (np.clip(np.rint(db / 3), -8, 7) + 8).astype(np.uint8)


def absolute_codes(observed, bands=48):
    """Section 5. Use 48 bands for 5C or 16 for the absolute-level controls."""
    energy = _energy(_stft(observed), _weights(bands))
    db = 10 * np.log10(np.maximum(energy / energy.max(), 1e-6))
    return np.rint(15 + db / 4).astype(np.uint8)


def reconstruct(carrier, codes, *, passes=4, absolute=False):
    """Decode the same simulated carrier for 5B (one pass) or R4 (four).

    Relative mode also supports the exploratory 2, 3, 6, 8 and 12 passes.
    For 5C supply the estimated excitation, absolute=True and 48-band codes.
    """
    if not isinstance(absolute, (bool, np.bool_)):
        raise ValueError("absolute must be boolean")
    allowed = (1, 4) if absolute else (1, 2, 3, 4, 6, 8, 12)
    if (
        isinstance(passes, bool)
        or not isinstance(passes, Integral)
        or passes not in allowed
    ):
        raise ValueError(f"Pass count must be an integer from {allowed}")
    passes = int(passes)
    q = np.asarray(codes)
    shapes = [(150, 16), (150, 48)] if absolute else [(150, 16)]
    if q.shape not in shapes or q.dtype.kind not in "iu" or q.min() < 0 or q.max() > 15:
        raise ValueError("Expected 150 frames of four-bit indices")
    q = q.astype(np.float64)
    w = _weights(q.shape[1])
    z = _stft(carrier)
    if absolute:
        target = 10 ** ((q - 15) * 4 / 10)
        noise = np.random.default_rng(951).standard_normal(SAMPLES)
        z = z / np.abs(z).max() + 1e-5 * _stft(noise) / 20
    else:
        gains = (q - 8) * 3
        target = _energy(z, w) * 10 ** (gains / 10)
        z *= 10 ** ((gains @ w.T) / 20)
        passes -= 1
    # Equation 2. Keep target fixed, measure residuals on each updated spectrum.
    for _ in range(passes):
        log_ratio = np.log(np.maximum(target, 1e-18) / np.maximum(_energy(z, w), 1e-18))
        z *= np.exp(0.5 * (log_ratio @ w.T))
    y = _synthesize(z)
    return y / max(1e-12, float(np.abs(y).max())) if absolute else y


def band_error(carrier, codes, waveform):
    """RMS dB deviation from the relative target after synthesis and reanalysis.

    Use the unnormalized reconstruction. Retain cells above one millionth
    of peak target power, as in the full three-second pass sweep.
    """
    q = np.asarray(codes)
    if q.shape != (150, 16) or q.dtype.kind not in "iu" or q.min() < 0 or q.max() > 15:
        raise ValueError("Expected 150 by 16 relative codes")
    w = _weights(16)
    db = (q.astype(float) - 8) * 3
    target = _energy(_stft(carrier), w) * 10 ** (db / 10)
    actual = _energy(_stft(waveform), w)
    active = target > target.max() * 1e-6
    error = 10 * np.log10(
        np.maximum(actual[active], 1e-18) / np.maximum(target[active], 1e-18)
    )
    return float(np.sqrt(np.mean(error**2)))
