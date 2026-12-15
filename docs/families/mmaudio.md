# MMAudio (sound for video)

Pack `graft.mmaudio` (`python/plugins/graft-mmaudio`), category Audio > Sound for video. Arch ids `mmaudio_16k` and `mmaudio_44k` (model kind
`mmaudio`). Sources: `graft_mmaudio/SOURCE.md` (MIT code vendored; licences at the pack root). No upstream package is imported and nothing is
fetched at run time.

## Node

**MMAudio (sound for video)** `MMAudio`

| Input | Notes |
|---|---|
| `video` | a Video value (Load video clip, Video from frames); frames must be in memory |
| `model` | the flow transformer file; its size (small, medium, large), version and 16 kHz or 44.1 kHz mode are read from its tensors |
| `prompt`, `negative_prompt` | CLIP text; an empty negative prompt uses the model's own empty text |
| `duration` | seconds of the clip to sound from its start; 0 = the clip's length up to 8 s |
| `steps` (25), `cfg` (4.5), `seed` | Euler flow matching with classifier-free guidance, as the reference |
| `precision` | auto = bf16 on a GPU, fp32 on the CPU; the audio VAE and vocoder always run in fp32 |

Outputs: `video` (the input frames with the new audio under them, replacing any audio they had; the audio is cut or padded with silence to the
clip's length) and `audio` (the sound alone, mono, 16 kHz or 44.1 kHz by model).

## Files

The model file needs its four companions in the same folder (or in an `ext_weights` folder next to it): the audio VAE (`v1-16` or `v1-44`), the
vocoder (`best_netG` for 16 kHz, the BigVGAN v2 generator for 44.1 kHz), `synchformer_state_dict` and the DFN5B CLIP file
(`open_clip_pytorch_model.bin` or a safetensors copy). `.pth`, `.pt` and `.bin` files are read weights-only; a file that needs more is refused.
The 44.1 kHz mode reuses the 16 kHz mode's Synchformer and CLIP files.

## Frames

CLIP sees 8 frames per second, each squashed to 384 x 384; the Synchformer sees 25 frames per second, short side 224, centre crop, in
overlapping 16-frame segments. Frames are picked by time from the clip's own rate, so a 1 fps clip of eight stills works. The models were trained on
8 s; shorter clips (at least 1 s) run with shorter sequences.

## Limits

- Longer than 8 s: sound the first 8 s (`duration`), or cut the clip and join the audio with the audio nodes.
- Output is mono; stereo is not produced by these models (UNCONFIRMED against a real run).
- Whether the DFN5B image normalisation is the OpenAI CLIP mean and standard deviation (used here) is UNCONFIRMED until a real-weight comparison.
