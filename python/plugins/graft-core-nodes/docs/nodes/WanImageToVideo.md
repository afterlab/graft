# Wan image to video

Image-to-video conditioning for Wan. With the Wan 2.1 VAE (I2V 14B, FLF2V 14B, Wan 2.2 I2V A14B): the start picture (and the end picture for first/last frame) is encoded with gray frames between into the conditioning channels, with its frame mask, on both prompts; the CLIP vision file (clip_vision_h) adds the pictures' CLIP features, which Wan 2.1 I2V and FLF2V need (Wan 2.2 A14B does not read them). Keyframe guides (Frame guide nodes) place pictures at any frame the same way: frame 0 is the start picture, -1 the end picture. With the Wan 2.2 VAE (TI2V 5B): the start picture becomes latent frame 0, kept clean while the rest is generated. Without pictures the latent is empty (text to video). The latent is the clip to sample; frames counts its pictures (4n+1).

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **VAE** (`Vae<A>`)
- **start_image** (`Image`, optional)
- **end_image** (`Image`, optional): First/last frame to video (Wan 2.1 FLF2V, Wan 2.2 I2V A14B).
- **Frame guides** (`Opaque<graft.core.frame_guides>`, optional): Keyframes from Frame guide nodes (role keyframe): each picture, or run of frames, is kept at its frame. Frame 0 stands for the start picture and the last frame for the end picture; a guide and a picture on the same frame is refused.
- **CLIP vision** (`ModelFile<clip_vision>`, optional): CLIP ViT-H/14 (clip_vision_h): needed by Wan 2.1 I2V and FLF2V.
- **width** (`Int`, default 832)
- **height** (`Int`, default 480)
- **frames** (`Int`, default 81): Pixel frames (4n+1).
- **batch** (`Int`, default 1, advanced)

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **latent** (`Latent<A>`)

Node type `graft.core@1.2/WanImageToVideo`, category `conditioning/video`.
