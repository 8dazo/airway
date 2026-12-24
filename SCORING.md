# Scoring and decoder specification

The reference analysis uses Python 3.11+ and NumPy 2.x. It was checked with Python 3.14.7 and NumPy 2.4.4. The [model manifest](data/models-voxpopuli.json) describes the separate CPU inference runs. Cross-machine bitwise identity is not guaranteed. One attempted sweep stopped before scoring when regenerated excitation differed on an AMD CPU. The unchanged notebook completed on an Intel Xeon CPU with all anchor digests matching. The source of the discrepancy remains unresolved.

## Sampling and challenges

The unit is one mono 16 kHz target recording. Place a 24,000–48,000 sample recording at the center of 48,000 samples with zeros around it, rounding left padding down. The target crop stays fixed across methods. The data guide lists corpus revisions and group sizes.

- The LibriSpeech dev-other pilot excluded speakers previously selected for development. Three interfering voices rotated across 15 targets. The later three-token minimum did not apply to this pilot.
- On VCTK, rank speakers and clips by ascending SHA-256 of the UTF-8 string `airway6a/` followed by the respective identifier. Exclude utterance numbers up to 25 and require at least three normalized words, finite nonconstant audio and a unique normalized reference. Retain the first 12 eligible candidates per speaker in hash order, then take the first unused text. The selected sequence supplies 40 targets, 20 maskers, then 30 more targets and 15 more maskers.
- On English VoxPopuli, scan test then validation and finish each started shard. Rank by the SHA-256 of `airway6d/` followed by the speaker identifier and break ties by the corresponding clip hash. Require known speaker, at least three normalized words, finite waveform and standard deviation of at least 1e-7. Exclude duplicate speakers, texts and padded PCM. Take 60 targets and 30 maskers.
- The two VCTK panels and VoxPopuli assign even target indices to competing speech and odd indices to synthetic noise. For competing speech, scale the padded interferer by the target-to-interferer standard deviation ratio times 10 raised to −10/20. For noise, use NumPy default_rng seeded by 51000 plus the panel offset (6000, 7000 or 8000 respectively) plus floor(index/2). The synthetic cycle is white at +10 and +5 dB, pink at +10, modulated at +10 and hum at +10. Remove the noise mean and scale by standard deviation over the padded input.
- Pink noise divides the white-noise Fourier coefficients by the square root of frequency in Hz floored at 40. Modulation multiplies white noise by 0.55 + 0.45 sin(2π · 4t + phase). Hum combines 0.15 times white noise with eight 60 Hz harmonics of amplitudes 1/k. Draw phases uniformly from [0, 2π) after the 48,000 standard normal samples.
- Center each observation and divide by the centered peak plus 1e-8. In the middle 1.6 seconds, divide the 15th percentile of 20 ms block standard deviations by the standard deviation of that middle region (floor 1e-9). Run GTCRN when this ratio is at least 0.10. Trim or zero-pad its output to 48,000 samples and normalize again. The bypass diagnostic skips GTCRN.

## Spectral interface

All public spectral functions take finite real arrays of 48,000 samples with nonzero energy. Supply the carrier externally. The fixed packet budget excludes shared inference models and excitation. A complete speech bit rate cannot be inferred from these sizes.

| Mode | Encoder | Carrier | Decoder setting |
| --- | --- | --- | --- |
| 5B and R4 | relative_codes | decoded geometry simulation | passes=1 or 4 |
| Relative sweep | relative_codes | same simulation | passes=2, 3, 6, 8 or 12 |
| A1 and H16/T16 | absolute_codes with 16 bands | simulation | absolute=True, passes=1 or 4 |
| E16/source16 | absolute_codes with 16 bands | excitation | absolute=True, passes=4 |
| 5C and T48 | absolute_codes with 48 bands | excitation for 5C or simulation for T48 | absolute=True, passes=4 |

The release omits the E48s temporal pooling and H48 three-bit profile, geometry transform, codec wrappers and inference pipeline. A four-bit array represents 150 windows by 16 or 48 bands. Serialized spectral bodies pack the earlier index in the high nibble and add four header bytes. The public API uses unpacked indices.

The relative encoder normalizes each signal’s Fourier power by its own global mean across time and frequency before band summation. It rounds 3 dB steps to nearest even, then clips. Relative pass one applies interpolated gains. Every further pass corrects residual band power against the fixed quantized target before a single overlap-add synthesis. Absolute decoding peak-normalizes the spectrum, adds the transform of Gaussian dither with seed 951 and waveform scale 0.0000005, then performs the specified number of residual updates.

The sweep measures RMS dB error against target band power both internally and after synthesis and reanalysis, before scoring normalization. Include time-band cells above one millionth of the peak target and floor powers at 1e-18. The public band_error function computes the waveform measurement. Reported spectral time in milliseconds is the median of three shuffled, warmed timings per input including gain unpacking and synthesis. Geometry decoding plus rendering was timed separately. Timing excludes model inference, scoring and file I/O.

## Scoring

1. Subtract the waveform mean over the full three seconds in float64. Multiply by the smaller of 0.085 divided by the crop standard deviation and 0.95 divided by the full absolute peak. Multiply by 32767, round to nearest even and store little-endian signed int16. SHA-256 covers all 48,000 samples. Divide by 32768 as float32, then select the target crop.
2. For TorchAudio WAV2VEC2_ASR_BASE_960H, apply layer normalization over the crop, take framewise argmax, merge consecutive repeated tokens, discard blank ID 0 and replace the word delimiter with a space. No external language model is used.
3. For Vosk small English US 0.15, create a fresh 16 kHz recognizer for each decode. Feed all cropped int16 samples at once. Append any accepted result and the final result. Use the bundled language resources without prompts.
4. For reference and prediction, apply Unicode NFKC, case-fold, delete straight and right curly apostrophes and take runs of ASCII lowercase letters or digits. The [scorer](scoring.py) returns reference length and unit-cost word Levenshtein distance. An empty prediction deletes every reference token. Insertions count, even above 100% WER. Sum edits across recordings before dividing by summed reference length.
5. Compute STOI and extended STOI with pystoi on the original normalized target crop and reconstructed float crop before PCM conversion. For DNSMOS, cyclically repeat the scored crop to 144,160 samples. Use the first 9.01 s window with sig_bak_ovr.onnx and map the third output x to −0.06766283 x² + 1.11546468 x + 0.04602535. These are automated measures.

For the 6B codec references, feed the filtered observation scaled to 95% peak range as signed PCM, adding a 320-sample flush block. libopus 1.4 used mono VoIP at 9,600 bits/s with VBR off (151 × 24 bytes, 104-sample delay). Speex 1.2.1 used wideband quality 3 with decoder enhancement (9,800 bits/s, 223-sample delay). Remove each fixed four-bit Speex terminator, pack 151 × 196 bits and pad the last byte for 3,700 bytes. Reinsert terminators before decoding. Both reference streams were decoded again with fresh decoders in the experiment.
