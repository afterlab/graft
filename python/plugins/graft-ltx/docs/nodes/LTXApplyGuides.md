# LTX frame guides

Condition an LTX-2.5 video on frame guides (Frame guide nodes): a keyframe guide at frame 0 replaces the first frames (image to video), one at a later frame (or -1, the last) is added as a keyframe at that time, each with its strength; control and reference guides are the in-context (IC-LoRA) videos shown beside the clip, at 1/downscale of its size (wire the model with its IC-LoRA to take the factor the LoRA records). Single pictures are re-compressed at H.264 CRF 18 first, as the model was trained (0 skips it). Wire the latent the sampler will take.

## Inputs

- **positive** (`Conditioning<ltx2>`)
- **negative** (`Conditioning<ltx2>`, optional)
- **VAE** (`Vae<ltx2>`)
- **latent** (`Latent<ltx2>`): The latent to sample (its size and frame count place the guides).
- **Frame guides** (`Opaque<graft.core.frame_guides>`)
- **crf** (`Int`, default 18, advanced): H.264 CRF for picture guides (18 for LTX-2.5). Needs an ffmpeg with libx264; 0 uses the pictures as they are.
- **downscale** (`Int`, default 1, advanced): Reference / control guides at 1/downscale of the clip's size (the IC-LoRA's reference_downscale_factor). The wired model's IC-LoRA wins when it records one.
- **model** (`Model<ltx2>`, optional): The model with its IC-LoRA: sets the size of control guides.

## Outputs

- **positive** (`Conditioning<ltx2>`)
- **negative** (`Conditioning<ltx2>`)

Node type `graft.ltx@1.1/LTXApplyGuides`, category `conditioning/video`.
