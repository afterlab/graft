# Wan MAGREF reference to video

Reference-to-video conditioning for Wan MAGREF (a Wan 2.1 I2V 14B model: load it with Load Wan model). Up to eight subject pictures (people, objects, a background) are laid out on one white canvas at the video size, in the order given, each scaled to fit its block with white padding; the canvas is encoded as the first frame with the region mask of the pictures, and its CLIP ViT-H features feed the image branch, on both prompts. Describe how the subjects appear and move in the prompt. The latent is the clip to sample.

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **VAE** (`Vae<A>`)
- **CLIP vision** (`ModelFile<clip_vision>`): CLIP ViT-H/14 (clip_vision_h), as for Wan 2.1 image to video.
- **references** (`Image`): Subject pictures, at most 8 in all (a batch counts as several); a transparent background is made white. A list, at least 1: the "Add" row under the last one adds another (a click, a wire dropped on it, or Alt+A with the node selected); the x on a row takes it out and the ones below move up.
- **width** (`Int`, default 832)
- **height** (`Int`, default 480)
- **length** (`Int`, default 81): Pixel frames (4n+1).
- **batch** (`Int`, default 1, advanced)

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **latent** (`Latent<A>`)
- **reference canvas** (`Image`)

Node type `graft.core@1.0/WanMagrefToVideo`, category `conditioning/video`.
