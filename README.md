# Airway

**Iterative spectral correction for speech reconstructed from compressed vocal tract geometry**

[Read the manuscript](paper/Airway.pdf) · [LaTeX source](paper/Airway.tex) · [Paired results](data/contrasts.csv) · [Study design and data](data/README.md) · [Scoring protocol](SCORING.md)

Can a decoder recover more words from the same packet? Airway measures how much energy is still missing or in excess in each frequency band after an initial correction. R4 applies three more corrections to the same simulated speech, using the same excitation, geometry and encoded gains as the one-pass baseline, 5B.

## Main result

On 60 English VoxPopuli segments mixed with another speaker or synthetic noise, the primary recognizer made **22 fewer word edits across 401 reference words**. The reduction was less certain with Vosk.

| Recognizer | 5B WER | R4 WER | Reduction in percentage points | Paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| wav2vec 2.0 | 80.55% | 75.06% | 5.49 | 1.69 to 9.67 |
| Vosk | 65.84% | 62.34% | 3.49 | −1.26 to 8.37 |

Lower word error rate (WER) is better. The Vosk interval includes zero. The 3,700-byte limit per three-second recording excludes excitation and shared models. These results measure automatic recognition. Listener performance and the full transmission rate remain unknown.

The paper also compares 5C, which encodes a 48-band envelope on estimated excitation, with the geometry baseline. A follow-up on previously examined mixtures found that skipping the noise filter helped recognition with competing speech but lowered predicted quality. The pooled benefit of bypass was uncertain.

## Reproduce the results

Use Python 3.11 or newer in an isolated environment. Once NumPy is installed, the analysis and tests run offline on a CPU.

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest -v
python3 reproduce.py
```

The verifier checks all 2,630 [score rows](data/scores.csv), the original 35 paired comparisons, [five additional manuscript intervals](data/additional.csv), and the LaTeX for Figures 2 and 3. It checks subject assignments and packet equality from recorded digests before resampling. CSV row order is immaterial.

For the supplementary tables and a one-million-draw sensitivity analysis, choose a new output directory.

```bash
python3 reproduce.py --sensitivity --out results
```

This command writes recalculated tables and both LaTeX figure fragments. [The data guide](data/README.md) explains the output files, resampling design and assumptions. The original estimates retain their 10,000 draws. The sensitivity run gives a wav2vec interval of 1.52 to 9.75 points and a Vosk interval of −1.31 to 8.42.

## Sensitivity and replay checks

Sections 4 and 7 report additional analyses on the original speakers. These checks measure sensitivity to resampling, scoring and pass count. Independent validation would require new speakers.

- **Speaker influence.** On VoxPopuli, R4 reduced wav2vec edits for 19 targets, tied for 31 and increased them for 10. The pooled reduction ranged from 3.64 to 6.32 points after omitting every possible pair of speakers. These are point estimates.
- **Scoring stability.** Across the VCTK II and VoxPopuli replays, all 360 one- and four-pass PCM digests matched. Vosk changed 25 transcripts and 16 edit counts. The wav2vec transcripts matched throughout. Each bootstrap interval conditions on one scoring run.
- **Pass count.** On 90 challenged inputs, reanalyzed waveform band error fell at every tested step. No alternative count clearly outperformed R4 on recognition in the 20 comparisons. This leaves the optimal count unresolved.

## Try the decoder

[The reference implementation](spectral.py) accepts a three-second, 16 kHz observed signal after preprocessing and a simulated carrier. This example uses synthetic waveforms to demonstrate the interface.

```python
import numpy as np
from spectral import relative_codes, reconstruct, band_error

carrier = np.random.default_rng(19).normal(size=48_000)
observed = np.convolve(carrier, [0.45, 0.50, 0.05], mode="same")
codes = relative_codes(observed, carrier)
baseline = reconstruct(carrier, codes, passes=1)
r4 = reconstruct(carrier, codes, passes=4)
for y in (baseline, r4):
    print(f"{band_error(carrier, codes, y):.3f} dB")
```

This example yields 0.726 and 0.141 dB. Other inputs can behave differently. The tests include a counterexample with alternating extreme codes.

For 5C, use `absolute_codes(observed, bands=48)` and pass the estimated excitation as the carrier with `absolute=True`. The routines expose unpacked quantizer indices. See the [supported modes](SCORING.md#spectral-interface) before comparing packet sizes.

## Scope of the release

The [scorer](scoring.py) exposes tokenization and edit distance for supplied text. The [spectral layer](spectral.py) accepts supplied carriers. The release supports offline checks of the published measurements and supplemental comparisons. It excludes source audio, transcripts, inference notebooks, learned transforms, model weights and the complete encoder. A hash match checks recorded identity, without independently recreating that signal.

## Build the paper

The [LaTeX article](paper/Airway.tex) has six figures, five tables and an inline bibliography. Keep [figures](paper/figures) beside Airway.tex when building. The repository copy omits the byline. Repository links and commit history may identify the author.

```bash
cd paper
pdflatex -no-shell-escape -halt-on-error Airway.tex
pdflatex -no-shell-escape -halt-on-error Airway.tex
```

The PDF was built with TeX Live 2026. Table 5 uses the replay measurements from `pass_summary.csv`. Its Vosk counts can differ from the original run in Figure 2.

## Regenerate the additional figures

The checked-in artwork is sufficient for the LaTeX build. To recompute the vector plots from the release, run these commands from the repository root. Use a fresh output directory.

```bash
python3 -m pip install 'matplotlib>=3.8,<4'
python3 plot_results.py --out plots
```

The [plotting script](plot_results.py) validates the input tables before drawing the following PDFs. The release was rendered with Matplotlib 3.11.2 and NumPy 2.5.5.

| File | Figure | Source |
| --- | --- | --- |
| model.pdf | 1 B–D | Illustrative pulses and a synthetic 32-section profile, followed by the decoder's actual 16 analysis weights |
| sweep.pdf | 4 | The 6C and 6D replay of challenged inputs. Positive values are WER reductions from the one-pass replay |
| components.pdf | 5 | VCTK I study 6B, using 232 words for every point. T48 exceeds the packet budget |
| speakers.pdf | 6 | The original 60 paired VoxPopuli challenges in study 6D. Counts refer to recordings, with one per speaker |

Figure 1A uses the unmodified [voice production illustration](https://www.nidcd.nih.gov/sites/default/files/Content%20Images/NIDCD-TakingCareOfYourVoice-Figure1.jpg) from [Taking Care of Your Voice](https://www.nidcd.nih.gov/health/taking-care-your-voice), National Institute on Deafness and Other Communication Disorders, National Institutes of Health. See the [NIDCD copyright policy](https://www.nidcd.nih.gov/policies). The drawings illustrate speech production. The study contains no anatomical measurements of these speakers.
