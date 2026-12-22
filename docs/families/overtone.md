# Overtone

Arch id `overtone` (a spectrogram network: 48 kHz stereo in, 48 kHz stereo out). Weights: mrfakename/overtone (`overtone-base.safetensors`, `overtone-small.safetensors`), Apache-2.0, not gated.
Code: `python/plugins/graft-restore/src/graft_restore/overtone`; sources in `overtone/SOURCE.md` (Apache-2.0, `LICENSE-overtone` in the pack).
Template: `assets/templates/overtone-restore-audio.graft`; example: `python/plugins/graft-restore/examples/overtone-restore-video-sound.graft`.

Restores compressed or band-limited stereo sound (MP3, AAC, Ogg Vorbis, Opus, low-passed) to 48 kHz stereo in two flow steps. The model works
directly on the spectrogram (Mid and Side channels, 2048-point STFT, magnitudes raised to the power 1/3): a 2-D convolutional U-Net with an axial
transformer in the middle, no vocoder. The authors call it experimental: the restored sound can have audible artefacts.

## Files

| File | Folder | Size | What |
| --- | --- | --- | --- |
| `overtone-base.safetensors` and `overtone-base.json` | `diffusion_models` | 62 MB | base, 30.8 M parameters, 0 to 9 kHz and 9 to 24 kHz read at two scales, with a gate |
| `overtone-small.safetensors` and `overtone-small.json` | `diffusion_models` | 37 MB | small, 18.7 M parameters, 32 equal bands |

- Both are declared downloads (Models, pinned to one revision of the release); no access request is needed.
- Base and small are told apart by the tensors (the file's metadata says the same). The JSON beside a file is optional: when it is there, it has to
  agree with the tensors (it is refused when it belongs to the other model), and it is where the time window of the attention would come from (null in both releases).

## Nodes

- **Load Overtone model** (`LoadOvertoneModel`): `dtype` auto computes in float32, as the release does; bf16 is there for a card with little free memory.
- **Overtone restore audio** (`OvertoneRestoreAudio`): `audio` of any sample rate and channel count; `steps` 1 to 8 (default 2, the release's); `seed`.
  The result is 48 kHz stereo of the same length: mono is copied to both sides, a clip with more channels keeps its first two, other rates are resampled
  first, input beyond full scale is clipped to it. Audio longer than 2.72 s goes through in overlapping chunks (a quarter overlap, faded into each other),
  each with the seed plus its number; the run shows progress per chunk and can be cancelled between chunks. Audio shorter than 4096 samples is padded with silence for the transform and cut back.
- To restore the sound of a video, take it out with **Video frames**, restore it and put it back with **Video from frames** (the example does so).

## Limits

- The noise is Graft's (seeded on the CPU), so a seed does not give the release's own sound for that seed. The sound is restored, not reproduced bit for bit.
- Not included: the release's midpoint solver, its command line and its training code.
- It is made for the damage listed above. Noise, reverb and clipping were not tried, and the model does not claim to repair them.

## Checked with the real files

The five clips the authors publish (8 s each, MP3 or M4A at 22.05 or 24 kHz, band-limited to 5 to 8 kHz) through the template with 2 steps, seed 42, and compared with the
published restored files. All outputs are finite, 48 kHz stereo and exactly as long as the input; each clip runs in four chunks. Spectrograms of the input, our result
and the published one were looked at together: the same structure appears above the cut-off (broadband sustain up to about 20 kHz, vertical bursts at the transients, a quieter top octave
where the music is quiet), and the mean level between 16 and 24 kHz is within 0.1 to 0.6 dB of the published file for the base model, against -139 dB in the
input. The log-spectral distance to the published file is 6.1 to 7.2 dB for the base model and 8.3 and 8.8 dB for the small one on the two clips tried (the distance of the damaged input to the published file is 43 to 53 dB), which is what a different noise draw gives for a model that generates the top octave. The
authors do not say which model made their samples; the base model's is closer. Run on the card, the base model took 0.76 GB and the small one 0.55 GB at its peak;
the small model also ran on the CPU and gave the same measures as on the card. The sound was not listened to by ear here. On tiny random weights the networks, the transform, the sampler and the chunking equal the release's own code (tests in `python/plugins/graft-restore/tests/test_overtone.py`).
