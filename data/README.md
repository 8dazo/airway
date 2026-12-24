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

- **study, subject, group, method** jointly identify an output. Subject numbers are local to a study. The 6E subset is renumbered. Keep the row order for exact seeded resampling.
- **words** counts reference tokens. **w2v** and **vosk** count word edits, including insertions and all deletions for empty hypotheses. Divide total edits by total reference words and multiply by 100 to compute WER.
- **bytes** counts packet bytes. Only Opus and Speex include all audio information required for decoding. **stoi**, **estoi** and **dns** are per-utterance STOI, extended STOI and predicted overall DNSMOS scores. Empty cells denote measurements that were not taken.
- **original** is the unmodified recording. **voice** and **mixture** add a second speaker. **synthetic** adds one of five disturbances. The **challenge** rows of [contrasts.csv](contrasts.csv) pool voice and synthetic conditions.
- **gain** for WER is control minus candidate, in percentage points. For other metrics it is candidate minus control, in score units. In 6E the later stage is the control so the reported change is the added error. **low** and **high** bound the percentile interval at the coverage in **level**. The two planned codec comparisons use 97.5% intervals. The others use 95%.
- **n** is the number of targets. The bootstrap draws targets 100,000 times with replacement, pairing methods within targets. In 6A through 6D and 7, even target indices received a competing speaker, odd indices synthetic noise; resampling stratifies competing voice against pooled synthetic noise (the five synthetic subtypes are pooled, as there is no subtype column), and original-condition rows are stratified by their assigned challenge condition. Studies 5C and 6E contain a single condition and are resampled unstratified. In study 7 the gate already passed through 31 originals, so both policies share their scores on those trials.
- [contrasts.csv](contrasts.csv) holds 37 paired comparisons. Three further intervals printed in the paper are not single contrasts and are computed and verified as derived checks in `reproduce.py`: the VCTK I 5B single-arm WER interval, and the challenge-minus-original interactions for the VoxPopuli R4 gain and the VCTK I T16 gain. Each interaction reuses one set of subject draws for the challenged and original conditions.

## System names

| IDs | Signal or method |
| --- | --- |
| input, front | Observed signal before and after the usual enhancement gate |
| full, geometry | Simulation with native or decoded areas before spectral correction |
| B, phase5b, R4 | Relative gains with one interpolated pass (B or phase5b), or that pass plus three residual updates (R4) |
| C, phase5c, source48 | 5C with 48 absolute levels on excitation |
| tract16, T16, H16 | Four residual updates with 16 absolute levels on simulated speech (no interpolated first pass) |
| A1 | One residual update on the H16 packet |
| E16, source16 | 16 absolute levels on excitation |
| E48s | 48 absolute levels on excitation, updated every 60 ms |
| T48, H48 | 48-band simulated carrier with full or reduced geometry budget, respectively |
| opus, speex | Complete codec references |
| _gate, _bypass | Usual enhancement policy or unconditional bypass paired with the named decoder |

## Sources

- [LibriSpeech](https://openslr.org/12/) supplied the dev-other pilot. The geometry transform was developed on [LibriTTS-R](https://openslr.org/141/).
- [VCTK 0.92](https://doi.org/10.7488/ds/2645) by J. Yamagishi, C. Veaux and K. MacDonald, University of Edinburgh, 2019, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The experiments used [this 16 kHz conversion](https://huggingface.co/datasets/saeedzou/vctk-16khz/tree/a60c148269aca03338719a42db1e795f497ca23c).
- [VoxPopuli](https://aclanthology.org/2021.acl-long.80/) by C. Wang and colleagues supplied English test and validation segments from [this revision](https://huggingface.co/datasets/facebook/voxpopuli/commit/db0a600a0776f910769e9dc1fdd7f218e8f78a45).
- [diffTLM](https://github.com/echen01/diffTLM/tree/cce8464fe9a8c1f8f781155bfb7f68217fae649a) and its [English weights](https://huggingface.co/emc348/difftlm) supplied the simulation and tube-area predictions; the excitation is derived from the observed signal (SwiftF0 pitch, LF glottal pulse and RMS amplitude), not a model output. [Model hashes and versions](models-voxpopuli.json) describe the VoxPopuli inference environment.

The measurements cover original, padded, mixed and reconstructed speech as described in [the manuscript](../paper/Airway.pdf). Audio, transcripts and model weights are excluded.
