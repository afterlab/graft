# MOSS-SoundEffect

Arch id `moss_sfx` (128-channel audio latents at 50 frames per second, 960 samples each; 48 kHz mono). Weights: MOSS-SoundEffect v2.0 by OpenMOSS-Team, Apache-2.0, not gated.
Code: `python/plugins/graft-music/src/graft_music/moss_sfx`; sources in `moss_sfx/SOURCE.md` (Apache-2.0, `LICENSE-moss-soundeffect` in the pack).
Template: `assets/templates/moss-sound-effect.graft`; example: `python/plugins/graft-music/examples/moss-sfx-chinese-and-ambience.graft`.

A sound effect or an ambience from a description in English or Chinese, up to 30 s. The model is a Wan-shaped audio DiT (30 blocks, width 1536,
12 heads) trained by flow matching; the text comes from Qwen3-1.7B, the sound is decoded by a DAC autoencoder.

## Files

| File | Kind / arch | Loader node |
|---|---|---|
| `MOSS-SoundEffect-v2.0` DiT (`diffusion_pytorch_model.safetensors`, 5.7 GB, bf16 or fp32 as you like) | `diffusion_model` / `moss_sfx` | Load MOSS-SoundEffect model |
| Qwen3-1.7B text encoder (the release's first shard, 3.4 GB; the second shard only holds the tied output head and is not needed) | `text_encoder` / `qwen3_1.7b` | Load MOSS-SoundEffect text encoder |
| `vae_128d_48k.pth` (the DAC autoencoder, a pickle, 0.3 GB) | `vae` / `moss_sfx` | Load MOSS-SoundEffect VAE |

- The three files download from Models (Hugging Face, pinned to one revision of the release); no access request is needed.
- The autoencoder is a Python pickle. Graft reads it weights-only: a file that holds anything but tensors and plain numbers is refused before any of it runs.
  The folder it sits in must be a `vae` folder, which is how it is told from other `.pth` files.
- The network's size (width, depth, heads) comes from the tensor shapes.

## Nodes

- **Load MOSS-SoundEffect model**, **Load MOSS-SoundEffect text encoder**, **Load MOSS-SoundEffect VAE**.
- **Empty MOSS-SoundEffect latent**: the latent is always 30 s long, as in the release. `seconds` (0.1 to 30) is the length you want; wire its `seconds` output
  to the prompt's `seconds` and to **Trim audio**'s `end`, which cuts the 30 s sound to it.
- **Text encode (MOSS-SoundEffect)**: the text is read as written (no weight markup), with ` duration: X.Xs` added from `seconds`; at most 512 tokens, the
  unused rows zeroed. An empty text is the unconditional prompt, so an empty negative prompt is the release's guidance.
- The shared **Sampler** runs the model: the defaults of the release are 100 steps, CFG 4, euler, scheduler simple (shift 5, which gives the release's sigmas).
  **VAE decode audio** and **Trim audio** finish the graph.

## Limits

- The noise is Graft's (seeded on the CPU), so a seed does not reproduce the release's own sound for that seed.
- The model denoises 30 s whatever the length asked for, so the cost does not fall with a shorter clip.
- Attention is the shared attention (SDPA or a faster kernel where installed); the release's flash-attn, SageAttention and compiled CUDA graphs are not used.
- Not included: training, the release's Gradio demo and its other presets.

## Checked with the real files

The card's prompt ("A dog barking loudly in a park.", 10 s, 100 steps, CFG 4), a Chinese prompt (rain on a tin roof and thunder, 8 s) and a 30 s forest
ambience, offline, with the real files: all finite and well inside full scale (the dog clip peaks at 0.999 with 8 of its 480,000 samples near full scale, the other two peak at 0.73 and 0.05).
The spectrogram of the dog clip shows about 14 separate bursts (barks) in 10 s, broadband to 18 kHz with a low voiced band; the rain clip shows continuous broadband noise with low
rumble from 2 s; the ambience shows bird-like tonal calls at 3 to 8 kHz at several times and a quiet noise bed. No sound of the release was available to compare with, so
the match is judged by ear and by spectrogram only. Peak memory of the three runs on the card was 6.1 GB (the DiT in bf16, the text encoder and the decoder).
On tiny random weights the DiT, the schedule and the decoder equal the release's own classes (tests in `python/plugins/graft-music/tests/test_moss_sfx.py`).
