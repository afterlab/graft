# Stem separation

Pack `graft.stems` (`python/plugins/graft-stems`), category Audio > Stems. Arch ids `bs_roformer`, `mel_band_roformer` and `demucs` (model kind
`stems`). Sources and licences: `graft_stems/roformer/SOURCE.md` and `graft_stems/demucs/SOURCE.md` (all MIT; licences at the pack root).
No upstream package is imported, and nothing is fetched at run time.

## Nodes

| Node | Inputs | Outputs |
|---|---|---|
| **Separate stems (RoFormer)** `SeparateStems` | `audio`, `model`, `chunk_size`, `overlap`, `dtype` | `stem`, `remainder` |
| **Separate stems (Demucs)** `DemucsStems` | `audio`, `model`, `shifts`, `overlap`, `seed` | `drums`, `bass`, `other`, `vocals`, `guitar`, `piano` |
| **Recombine stems** `Recombine` | any of the six stems, each with a gain in dB, `prevent_clip` | `audio` |

- Every input clip is resampled to 44.1 kHz stereo (mono is duplicated); the outputs are 44.1 kHz stereo.
- **RoFormer**: BS-RoFormer and Mel-Band RoFormer, safetensors or a plain tensor dictionary (`.ckpt`, read weights-only). The released
  files carry no config: width, depth, heads, band layout, attention gates and norms are read from tensor names and shapes. What shapes
  cannot say (STFT hop 441, chunk 352,800 samples for Mel-Band RoFormer and 485,100 for BS-RoFormer, overlap 2) comes from the defaults in
  `graft_stems/roformer/configs/`; a YAML with the same name next to the weights (Music-Source-Separation-Training format) replaces them.
  `stem` is what the checkpoint was trained to extract (vocals for the common releases); `remainder` is the input minus `stem`.
  Chunks overlap-add with a fade window; `dtype` fp32 is the reference, fp16 and bf16 are faster.
- **Demucs**: `htdemucs` and `htdemucs_6s` are one `.th` file each. `htdemucs_ft` is four files (one per source); choose any of them and keep all
  four in one folder, the node finds the others by their names. With a four-source model `guitar` and `piano` are silent. Segments of the
  model's length overlap by `overlap` (default 0.25) with a triangular cross-fade; `shifts` random time shifts are averaged (default 1, drawn from `seed`).
- **Stems view**: both separation nodes show their stems as stacked lanes on one clock after a run, with solo, mute and a gain in dB per lane (the mix is heard as you change it). **Apply** adds an Audio gain node for every heard stem whose gain is not 0 dB, a Make list and a Mix audio list to the right of the node, in one edit. A `PlaceAt` node wired straight to a stem output shows as a read-only bar on a "placed clips" lane.
- **Recombine**: connect the stems you want; `-96` dB mutes one (a karaoke mix is the others with vocals at -96).

## Limits

- Linear-attention RoFormers and checkpoints with several mask estimators (all-stems RoFormers) are refused with a clear message.
- Demucs models trained without complex-as-channels (`cac=False`) and diffq-quantised checkpoints are not supported.
- A `.th` file named like a Demucs release in a stems folder (`<signature>-<checksum>.th`) is found by name; other `.th` and `.ckpt` files are not recognised
  by the header scan: pick them in the node's file chooser.

## Checked with the real files

On a 30 s song, offline: BS-RoFormer and Mel-Band RoFormer vocals match the Music-Source-Separation-Training run at 87 dB SDR (fp16: 51 dB); Demucs htdemucs,
htdemucs_ft and htdemucs_6s match upstream at 37 to 72 dB per stem, and their stems sum back to the input. The 4-source models give silent guitar and piano
stems; htdemucs_6s fills piano and only faintly guitar (the song has none). A run takes 2 to 7 s on a 24 GB card.

## Measured for 0.1.0

A 12 second clip with a voice. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory |
|---|---|---|---|
| [Stem separation into vocals and instrumental](../../assets/templates/stems-vocals.graft) | 12.0 s of sound | 3.2 s | – |
| [Stem separation with Demucs: four stems and a karaoke mix](../../assets/templates/stems-demucs-karaoke.graft) | 12.0 s of sound | 5.2 s | – |
| [Stem separation with Demucs, the shipped example](../../python/plugins/graft-stems/examples/stems-demucs-karaoke.graft) | 12.0 s of sound | 2.2 s | – |
| [Stem separation with RoFormer, the shipped example](../../python/plugins/graft-stems/examples/stems-vocals.graft) | 12.0 s of sound | 3.2 s | – |
