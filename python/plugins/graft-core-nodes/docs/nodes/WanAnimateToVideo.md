# Wan animate to video

Wan 2.2 Animate conditioning for one segment of length frames: the reference character (fitted to the size), its CLIP vision features, the segment's frames of the pose video and the 512 x 512 face video (Wan animate preprocess makes both from a driving clip); the clip plays at the pose video's frame rate. Replace mode: with a background video and a person mask the character is put into the driving clip (the relight LoRA helps it match the light). To continue a longer clip, give the video so far: its last overlap frames start this segment. Decode with Wan animate decode.

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **VAE** (`Vae<A>`)
- **CLIP vision** (`ModelFile<clip_vision>`): CLIP ViT-H/14 (clip_vision_h).
- **Reference image** (`Image`)
- **pose_video** (`Video`)
- **face_video** (`Video`): 512 x 512 face crops, one per pose frame.
- **background_video** (`Video`, optional): Replace mode: the driving clip with the person removed.
- **mask_video** (`Video`, optional): Replace mode: the person mask (white) per frame.
- **previous_video** (`Video`, optional): The video so far (Wan animate decode of the previous segment).
- **segment** (`Int`, default 0): Which segment: it starts at frame segment x (length - overlap).
- **overlap** (`Int`, default 1): Frames a segment takes from the previous one (the release uses 1 or 5).
- **width** (`Int`, default 832)
- **height** (`Int`, default 480)
- **length** (`Int`, default 77): Frames per segment (4n+1; the release uses 77).

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **latent** (`Latent<A>`)
- **segments** (`Int`)

Node type `graft.core@1.0/WanAnimateToVideo`, category `conditioning/video`.
