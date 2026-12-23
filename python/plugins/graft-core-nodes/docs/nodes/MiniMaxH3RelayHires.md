# Relay hires (MiniMax H3)

Redraw a MiniMax H3 take at a larger size: its frames are upscaled to width x height (with an upscale model at its own scale, then resized; Lanczos without one), encoded by the video VAE, and the transformer redraws their detail in a few euler steps from sigma_start down to 0 on the take's conditioning (one pass), its sound kept as it is. 0.60 keeps a 0.5 MP take, higher redraws more. A window over 0 lets each video frame see only the latent frames near it and every anchor_stride-th one (faster at 2 MP; keep the anchors, or still lines boil). Keyframes made for the take's size are dropped: the frames already show them. Decode the result with Split audio-video latent and VAE decode.

## Inputs

- **model** (`Model<h3>`): The take's model (Ref2VA or FL2VA), usually with a few-step LoRA.
- **positive** (`Conditioning<h3>`): The take's conditioning.
- **latent** (`Latent<h3>`): The take's latent (Empty MiniMax H3 latent or the sampled one): its frame count, and the sound that is kept.
- **images** (`Image`): The take's frames (decoded, or rendered).
- **Video VAE** (`Vae<h3>`)
- **width** (`Int`, default 1920)
- **height** (`Int`, default 1088)
- **upscale_model** (`Opaque<graft.core.upscale_model>`, optional): An upscale model (Load upscale model); none: Lanczos.
- **sigma_start** (`Float`, default 0.6): Where the redraw starts: 0.60 for a 0.5 MP take keeps it, 0.45 from 1 MP; higher redraws more.
- **steps** (`Int`, default 1)
- **window** (`Int`, default 0): Latent frames on either side a video frame attends to (0 = all).
- **anchor_stride** (`Int`, default 8, advanced): With a window: every n-th latent frame is seen by all.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0})
- **tiled** (`Bool`, default true, advanced): Encode the frames in spatial tiles.

## Outputs

- **latent** (`Latent<h3>`)

Node type `graft.core@1.0/MiniMaxH3RelayHires`, category `latent/upscale`.
