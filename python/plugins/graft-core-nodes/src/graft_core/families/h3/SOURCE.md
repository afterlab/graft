# MiniMax H3 sampling parts: sources

| File | What | Source |
| --- | --- | --- |
| `ref2va.py`, `adapter.py` (keyframes in Ref2VA) | keyframe guides of a Ref2VA run: the guide's latent noised to t = 0.999 and packed after the text, on the generated clip's grid and clock (the first frame at the clip's first time, the last at 5/3 of the frames after it) | Graft's own code after the behaviour of ComfyUI's `MiniMaxH3AddGuide` (comfy_extras), read for behaviour only, no code taken |
| `adapter.py` (`window_plan`, `windowed`) | temporal window attention for a relay hires pass: the clip's rows in chunks of `window` latent frames, each attending to everything before the clip, the frames within `window` of it and every `anchor_stride`-th frame beyond | adapted from tazmannner/ComfyUI-H3-RelayHires (MIT), `nodes.py` `_Window.plan` and `_window_override`, on Graft's attention hook |
| `relay.py` | relay hires: the frames upscaled (the upscale model, then area or bicubic to the size; Lanczos without one), encoded, and a short low-noise pass from `sigma_start` with the sound kept, keyframes that no longer fit dropped | Graft's own code after the behaviour of ComfyUI-H3-RelayHires (MIT) `H3RelayHires`: the upscale, the sigma line from `sigma_start` to 0, the window and anchor settings |

ComfyUI-H3-RelayHires is MIT (Copyright 2026 tazmannner); its window plan is adapted, its other code is followed for behaviour only.
Its tiny assist VAE and its TAE latent decoder are not used: Graft encodes the frames with the H3 video VAE.
