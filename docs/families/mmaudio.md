# MMAudio (sound for video)

Pack `graft.mmaudio` (`python/plugins/graft-mmaudio`), category Audio > Sound for video. Arch ids `mmaudio_16k` and `mmaudio_44k` (model kind
`mmaudio`). Sources: `graft_mmaudio/SOURCE.md` (MIT code vendored; licences at the pack root). No upstream package is imported and nothing is
fetched at run time.

## Node

**MMAudio (sound for video)** `MMAudio`

| Input | Notes |
|---|---|
| `video` | a Video value (Load video, Video from frames); frames must be in memory |
| `model` | the flow transformer file; its size (small, medium, large), version and 16 kHz or 44.1 kHz mode are read from its tensors |
| `prompt`, `negative_prompt` | CLIP text; an empty negative prompt uses the model's own empty text |
| `duration` | seconds of the clip to sound from its start; 0 = the clip's length up to 8 s |
| `steps` (25), `cfg` (4.5), `seed` | Euler flow matching with classifier-free guidance, as the reference |
| `dtype` | auto = bf16 on a GPU, fp32 on the CPU; the audio VAE and vocoder always run in fp32 |

Outputs: `video` (the input frames with the new audio under them, replacing any audio they had; the audio is cut or padded with silence to the
clip's length) and `audio` (the sound alone, mono, 16 kHz or 44.1 kHz by model).

## Files

The model file needs its four companions in the same folder (or in an `ext_weights` folder next to it): the audio VAE (`v1-16` or `v1-44`), the
vocoder (`best_netG` for 16 kHz, the BigVGAN v2 generator for 44.1 kHz), `synchformer_state_dict` and the DFN5B CLIP file
(`open_clip_pytorch_model.bin` or a safetensors copy). `.pth`, `.pt` and `.bin` files are read weights-only; a file that needs more is refused.
The 44.1 kHz mode reuses the 16 kHz mode's Synchformer and CLIP files (checked: no copies of its own are needed). The flow transformer releases are pickles
(`mmaudio_small_16k.pth`, `mmaudio_large_44k_v2.pth`, ...); in an `mmaudio` folder Graft lists those named like a release as kind `mmaudio` and takes the arch
(`mmaudio_16k` or `mmaudio_44k`) from the name, and leaves their companion files out of the picker.

## Frames

CLIP sees 8 frames per second, each squashed to 384 x 384; the Synchformer sees 25 frames per second, short side 224, centre crop, in
overlapping 16-frame segments. Frames are picked by time from the clip's own rate, so a 1 fps clip of eight stills works. Frame times, sizes, the
crop and the 8-bit resize follow the reference's video reader (`load_video`), so the same file gives the model the same pixels. The models were
trained on 8 s; shorter clips (at least 1 s) run with shorter sequences. A clip is sounded for its whole length (121 frames at 24 fps: 5.04 s); the
reference's reader stops at the last frame's time (5.00 s).

## Limits

- Longer than 8 s: sound the first 8 s (`duration`), or cut the clip and join the audio with the audio nodes.
- Output is mono at 16 kHz or 44.1 kHz, as checked on real runs (the audio of the MP4 too); these models do not make stereo.
- **The 16 kHz small model can fall silent on still pictures.** On eight stills at one frame per second it gives rain-like sound for about 4 s and then
  silence to 8 s, and the official code does the same: it is the model's answer to a slideshow (the same stills as a moving 25 fps clip, or a 6 s clip,
  fill the whole length). The shipped example and template sound a moving clip with the 44.1 kHz model.
- The 44.1 kHz run is cut at 8.00 s while the sound goes on (an abrupt stop, no click in the spectrogram).

## Checked

Run offline on a 24 GB card with eight SDXL stills at 1 fps (both models, 8 s), and a 3 s clip: the small 16 kHz model (`small_16k`) and the large 44.1 kHz model
(`large_44k_v2`) each take about 7 to 12 s for the node (64 CLIP frames and 200 Synchformer frames for 8 s; 24 and 75 for 3 s). The MP4 has 8.000 s of video
and audio (3.000 s for the short clip). The same seed gives identical audio (difference 0). The CLIP normalisation (OpenAI mean and standard deviation) is what
upstream MMAudio applies to the DFN5B input. An empty prompt gives short bursts and then silence, so the prompt matters.

The example's clip (`input/dog-bark.mp4`, a small dog barking, 640 x 352, 121 frames at 24 fps, made with Wan 2.2 TI2V 5B) with the 44.1 kHz model and
the prompt "a small dog barking": 5.04 s of mono sound, 40 CLIP and 126 Synchformer frames, 10 to 15 s for the node with the model load. The barks come
when the dog opens its mouth (at 1.9, 2.5, 3.7 and 4.7 s, within about 0.1 s of the frames), and it is quiet while the mouth is shut (1.5 to 1.8 s,
3.3 to 3.6 s); one bark at 4.1 s comes about 0.25 s before the dog turns its head and barks. Against the official MMAudio code (hkchengrex/MMAudio
974010a, its own `load_video` on the same file, same seed and start noise, float32 on the CPU): the port gives the official latent and audio exactly on
the official frames (max abs 0), and to float rounding when it reads the frames itself (audio max abs 6e-4); in bf16 the latent is 6 % (relative rms) from the
official bf16 run, while the official's own bf16 run is 5 % from its float32 run.

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB |
|---|---|---|---|---|
| [MMAudio sound for a video](../../assets/templates/mmaudio-sound-for-video.graft) | 640x352, 121 frames | 12 s (0.8 s) | 6.9 GB | 19 s, 6.9 GB |
| [MMAudio sound for a barking dog](../../python/plugins/graft-mmaudio/examples/mmaudio-sound-for-video.graft) | 640x352, 121 frames | 12 s (0.8 s) | 6.9 GB | 12 s, 6.9 GB |
