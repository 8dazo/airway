# Guide to the measurements

Each row of [scores.csv](scores.csv) describes one system output for a target and condition. The 2,630 rows include repeated conditions, reused controls and multiple methods per target. They cannot be counted as independent participants.

| Study ID | Recordings | Target count | Comparison | Bootstrap seed |
| --- | --- | ---: | --- | ---: |
| 5C | LibriSpeech dev-other | 15 | Pilot with three reused interfering voices | 95301 |
| 6A | VCTK I | 40 | Geometry alone, 5B and 5C | 96001 |
| 6B | Same VCTK I targets | 40 | Opus, Speex and component comparisons | 96002 |
| 6C | VCTK II | 30 | Hybrid test and exploratory R4 comparison | 96003 |
| 6D | VoxPopuli | 60 | Prespecified R4 versus 5B comparison | 96004 |
| 6E | VoxPopuli subset | 30 | Error changes between reconstruction stages | 96005 |
| 7 | Same VoxPopuli targets | 60 | Filter bypass diagnostic | 97001 |

## Reading the CSV files

- **study, subject, group, method** jointly identify an output. Subject numbers are local to a study. The 6E subset is renumbered. The verifier sorts numerically by subject within each method and condition before drawing samples.
- **words** counts reference tokens. **w2v** and **vosk** count word edits, including insertions and all deletions for empty hypotheses. Divide total edits by total reference words and multiply by 100 to compute WER.
- **bytes** counts packet bytes. Only Opus and Speex include all audio information required for decoding. **stoi**, **estoi** and **dns** are per-utterance STOI, extended STOI and predicted overall DNSMOS scores. Empty cells denote measurements that were not taken.
- **original** is the unmodified recording. **voice** and **mixture** add a second speaker. **synthetic** adds one of five disturbances. The **challenge** rows of [contrasts.csv](contrasts.csv) pool voice and synthetic conditions.
- **gain** for WER is control minus candidate, in percentage points. For other metrics it is candidate minus control, in score units. In 6E the later stage is the control so the reported change is the added error. **low** and **high** bound the percentile interval at the coverage in **level**. The two planned codec comparisons use 97.5% intervals. The others use 95%.
- **n** is the number of targets. The bootstrap draws targets 10,000 times with replacement, pairing methods within targets. In 6A through 6D and 7, even target indices received a competing speaker, odd indices synthetic noise. The pooled and original comparisons preserve these strata. In study 7 the gate already passed through 31 originals, so both policies share their scores on those trials.

## Additional data and checks

[additional.csv](additional.csv) preserves five other manuscript intervals independently of the original 35-row table. All use wav2vec 2.0 and 95% coverage. The direction field distinguishes the following quantities.

| Direction | Definition | Units |
| --- | --- | --- |
| absolute_wer | Single-arm WER in 6A, with the candidate left blank | percent |
| challenge_minus_original_gain | Control minus candidate WER on challenges, less the same difference on originals, using identical target draws | percentage points |
| later_minus_earlier | Later stage (candidate) minus earlier stage (control) in 6E. Positive values indicate more errors | percentage points |

[trials.csv](trials.csv) has 550 rows keyed by study, subject and group. Each target has an original and a challenge. Target keys link repeated uses of the same recording across studies. L marks LibriSpeech, I and II mark the two VCTK panels and V marks VoxPopuli. The 6E local index maps to twice that index in 6D. Masker keys link repeated competing voices. The pilot used three maskers across 15 targets. Pilot intervals condition on those voices. VCTK I, VCTK II and VoxPopuli each used a distinct masker per competing-voice trial, with 20, 15 and 30 maskers respectively. A replay reuses the same pair.

- **split** is the corpus partition. VCTK uses a mirror labeled train. The 60 VoxPopuli targets comprise 39 test and 21 validation segments. The labels describe the source corpus, without certifying what a pretrained model has seen.
- **samples** and **pad** give retained duration and left padding in samples at 16 kHz. The crop is the half-open interval from pad to pad + samples.
- **condition** names the actual disturbance or original. **gate** records whether the standard policy would filter this input. In study 7 the bypass policy always skips filtering.
- [digests.csv](digests.csv) uses the four score keys. **source** names the study that actually scored the output. Rows reused in 7 from 6D are labeled 6D. **packet_sha256** covers the spectral bytes followed by geometry where present, geometry alone for decoded geometry, or the packed codec stream. Separately stored components use this canonical order. Native simulation has no packet. **pcm_sha256** covers the full 48,000-sample scoring PCM before cropping. Input and front-end references omit both hashes. Digests identify equal records, without disclosing their bytes.
- [checksums.json](checksums.json) fingerprints each CSV after sorting compact JSON records with sorted keys, joined by LF without a trailing LF. This catches changes even to fields that do not enter a plotted result. It is an integrity check against accidental edits, not proof of provenance.

## Supplementary analyses

[passes.csv](passes.csv) contains 1,260 outputs from an exploratory repeat on panels 6C and 6D. The study column links to the original panel. The scored run is separate. One and four passes reuse the original packet and reproduce the original scored waveform digests. For those passes the two changed flags indicate a raw transcript difference relative to the first run. They are blank for other counts. Transcript flags are observations, since the texts are withheld. The edit counts allow direct checks of changes in error totals.

[clipping.csv](clipping.csv) contains a single row per input, independent of pass count. Low and high count rounded codes outside −8 to +7 before clamping. Endpoint counts include all codes at the respective limits after clamping. Each three-second input has 2,400 codes including padding. Across challenged inputs the clipped fractions were 321/72,000 for VCTK II and 2,239/144,000 for VoxPopuli. Counts are measured in the encoder, which cannot be recovered from the final packet alone.

Run `python3 reproduce.py --sensitivity --out results` from the repository root. In addition to both interval tables and figures, it exports the following summaries.

| File | Contents |
| --- | --- |
| pass_summary.csv | Pooled WER in percent, mean signal measures and median timings by panel, condition and pass count |
| pass_comparisons.csv | Candidate reduction from four passes, in points, two-sided exact paired sign-flip p and Holm-adjusted p across 20 comparisons |
| replay.csv | Counts of changed transcripts and edits, first-run and replay WER reductions, and the first-run sign-flip p |
| clipping_summary.csv | Sums of clipped codes and endpoint counts by condition |
| sensitivity.csv | Optional million-draw percentile intervals for 6D and the selected competing-voice diagnostic in 7, equal-target sensitivity, exact tests and leave-two ranges |

The challenge aggregate contains the voice and synthetic subgroups. Do not add the aggregate to its components. The Holm family consists of five alternative counts (2, 3, 6, 8, 12) by two recognizers and two corpora on challenged inputs. The exact sign-flip statistic sums paired edit differences under independent label exchanges within targets. The exact sign test drops ties and uses the two-sided binomial tail under equiprobable directions. Leave-two ranges cover every pair of omissions. They describe point estimates. The equal-target calculation averages individual WER reductions instead of pooling words.

The sensitivity analysis restarts each study seed and draws in blocks of 10,000. Original bootstrap estimates remain fixed. Synthetic disturbances form one stratum. A recording keeps its assigned stratum even in the original condition. Subgroup contrasts are descriptive. The target bootstrap does not model decoding variation between runs.

## System names

| IDs | Signal or method |
| --- | --- |
| input, front | Observed signal before and after the usual enhancement gate |
| full, geometry | Simulation with native or decoded areas before spectral correction |
| B, phase5b, R4 | Relative gains with one pass (B or phase5b) or four passes (R4) |
| C, phase5c, source48 | 5C with 48 absolute levels on excitation |
| tract16, T16, H16 | Four passes with 16 absolute levels on simulated speech |
| A1 | One pass on the H16 packet |
| E16, source16 | 16 absolute levels on excitation |
| E48s | 48 absolute levels on excitation, updated every 60 ms |
| T48, H48 | 48-band simulated carrier with full or reduced geometry budget, respectively |
| opus, speex | Complete codec references |
| _gate, _bypass | Usual enhancement policy or unconditional bypass paired with the named decoder |

The 6B T48 arm exceeds the 3,700-byte cap. Across the 40 challenges it required 6,097–6,100 bytes and made 96 wav2vec edits in 232 words (41.38% WER). It is an over-budget diagnostic and is excluded from budget-matched claims.

## Sources

- [LibriSpeech](https://openslr.org/12/) supplied the dev-other pilot. The geometry transform was developed on [LibriTTS-R](https://openslr.org/141/).
- [VCTK 0.92](https://doi.org/10.7488/ds/2645) by J. Yamagishi, C. Veaux and K. MacDonald, University of Edinburgh, 2019, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The experiments used [this 16 kHz conversion](https://huggingface.co/datasets/saeedzou/vctk-16khz/tree/a60c148269aca03338719a42db1e795f497ca23c).
- [VoxPopuli](https://aclanthology.org/2021.acl-long.80/) by C. Wang and colleagues supplied English test and validation segments from [this revision](https://huggingface.co/datasets/facebook/voxpopuli/commit/db0a600a0776f910769e9dc1fdd7f218e8f78a45).
- [diffTLM](https://github.com/echen01/diffTLM/tree/cce8464fe9a8c1f8f781155bfb7f68217fae649a) and its [English weights](https://huggingface.co/emc348/difftlm) supplied the simulation and excitation estimates. [Model hashes and versions](models-voxpopuli.json) describe the inference environment. All seven original study manifests and the pass sweep reported the same model hashes and listed versions. The checkpoint is `emc348/difftlm`, file `difftlm-english.safetensors`.

The measurements cover original, padded, mixed and reconstructed speech as described in [the manuscript](../paper/Airway.pdf). Audio, transcripts and model weights are excluded.
