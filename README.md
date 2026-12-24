# Airway

**Iterative spectral correction for speech reconstructed from compressed vocal tract geometry**

[Read the manuscript](paper/Airway.pdf) · [LaTeX source](paper/Airway.tex) · [Paired results](data/contrasts.csv) · [Study design and data](data/README.md)

Can a decoder recover more words from the same packet? Airway measures how much energy is still missing or in excess in each frequency band after an initial correction. R4 applies three more corrections to the same simulated speech, using the same shared, untransmitted excitation, geometry and encoded gains as the one-pass baseline, 5B.

## Main result

On 60 English VoxPopuli segments mixed with another speaker or synthetic noise, the primary recognizer made **22 fewer word edits across 401 reference words**. The reduction was less certain with Vosk.

| Recognizer | 5B WER | R4 WER | Reduction in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| wav2vec 2.0 | 80.55% | 75.06% | 5.49 | 1.51 to 9.75 |
| Vosk | 65.84% | 62.34% | 3.49 | −1.32 to 8.40 |

Lower word error rate (WER) is better. The Vosk interval includes zero. The 3,700-byte limit per three-second recording excludes excitation and shared models. These results measure automatic recognition. Listener performance and the full transmission rate remain unknown.

The paper also compares 5C, which encodes a 48-band envelope on the shared excitation, with the geometry baseline. A follow-up on previously examined mixtures found that skipping the noise filter helped recognition with competing speech but lowered predicted quality. The pooled benefit of bypass was uncertain.

## Reproduce the results

Use Python 3.11 or newer in an isolated environment. Once NumPy is installed, the analysis and tests run offline on a CPU.

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest -v
python3 reproduce.py
```

The script recomputes 37 paired comparisons and their bootstrap intervals (100,000 draws) from [per-target measurements](data/scores.csv), plus three derived checks printed in the paper that are not single contrasts. It checks them against the result table and verifies the plotted estimates in Figures 2 and 3. To export the recalculated CSV and both LaTeX plot fragments, run `python3 reproduce.py --out results` with a new directory name.

## Try the decoder

[The reference implementation](spectral.py) accepts a three-second, 16 kHz observed signal after preprocessing and a simulated carrier. This example uses synthetic waveforms to demonstrate the interface.

```python
import numpy as np
from spectral import relative_codes, reconstruct

carrier = np.random.default_rng(19).normal(size=48_000)
observed = np.convolve(carrier, [0.45, 0.50, 0.05], mode="same")
codes = relative_codes(observed, carrier)
baseline = reconstruct(carrier, codes, passes=1)
r4 = reconstruct(carrier, codes, passes=4)
```

For 5C, use `absolute_codes(observed, bands=48)` and pass the shared excitation as the carrier with `absolute=True`. The routines expose unpacked quantizer indices. The reference code covers spectral encoding and decoding once a carrier is available. Recreating the original waveforms and recognizer predictions requires external corpora, models and inference procedures described in the paper. This release supports reanalysis of the recorded measurements.

## Build the paper

The [source](paper/Airway.tex) embeds the figures and bibliography. Run `tectonic paper/Airway.tex` or compile twice with XeLaTeX. The included PDF is the anonymous review manuscript.
