# Wan animate-2 to video

Wan 2.2 Animate-2 conditioning for one segment of length frames: the reference character (letterboxed to the size) and its CLIP vision features, the segment's frames of the driving clip (its motion is copied in context, with the reference prompt and the CLIP features of the clip's first frame), and to continue a longer clip the video so far (its last overlap frames start this segment). Decode with Wan animate decode.

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **reference** (`Conditioning<A>`): The reference prompt of the driving clip (diffusers' default: 人物动作的参考视频).
- **VAE** (`Vae<A>`)
- **CLIP vision** (`ModelFile<clip_vision>`): CLIP ViT-H/14 (clip_vision_h).
- **Reference image** (`Image`)
- **driving_video** (`Video`): The driving clip, at the model's 24 fps (Video resample).
- **previous_video** (`Video`, optional): The video so far (Wan animate decode of the previous segment).
- **segment** (`Int`, default 0)
- **overlap** (`Int`, default 1): Frames a segment takes from the previous one.
- **width** (`Int`, default 832)
- **height** (`Int`, default 480)
- **length** (`Int`, default 81): Frames per segment (4n+1).

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **latent** (`Latent<A>`)
- **segments** (`Int`)

Node type `graft.core@1.0/WanAnimate2ToVideo`, category `conditioning/video`.
