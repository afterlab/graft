# Wan sound to video

Speech-to-video conditioning for Wan 2.2 S2V, one clip of length frames at 16 fps: the reference picture (the person, kept at model time 0), the speech's wav2vec2 features for this clip's time window, an optional pose video (16 fps) and, to continue a longer video, the video so far (its last 73 frames are the motion frames). The negative side gets the same inputs with silent audio. Decode with Wan S2V decode. clips tells how many clips the speech fills.

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **VAE** (`Vae<A>`)
- **audio_encoder** (`ModelFile<audio_encoder>`): wav2vec2-large English (wav2vec2_large_english or the release's wav2vec2-large-xlsr-53-english).
- **audio** (`Audio`)
- **Reference image** (`Image`)
- **pose_video** (`Video`, optional): Pose frames (for example DWPose) at 16 fps; the clip's window is used.
- **previous_video** (`Video`, optional): The video so far (Wan S2V decode of the previous clip): continue from its last 73 frames.
- **clip** (`Int`, default 0): Which clip of the speech: frames clip x length .. (clip + 1) x length.
- **width** (`Int`, default 832)
- **height** (`Int`, default 480)
- **length** (`Int`, default 80): Frames per clip (4n; the release uses 80).

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **latent** (`Latent<A>`)
- **clips** (`Int`)

Node type `graft.core@1.0/WanSoundToVideo`, category `conditioning/video`.
