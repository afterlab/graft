# Text encode with references (MiniMax H3 Ref2VA)

Encode a MiniMax H3 Ref2VA request (use the Ref2VA transformer file): the prompt and an ordered list of references from MiniMax H3 reference nodes. The Qwen3-VL encoder reads each reference's label and vision blocks before the prompt (a video at 2 frames per second); the video VAE encodes the pictures and videos and the audio VAE the sound, all held as anchors of the whole run. Refer to the references as Picture 1, Video 1, Audio 1 in the prompt. The latent sets the canvas and length (references never do). Frame guides (role keyframe, at frame 0 and/or -1) pin the clip's first and last frame besides: each is put on the canvas (cover-cropped), encoded by the video VAE and held at its frame, as MiniMax H3 guides are; the prompt does not see them.

## Inputs

- **Text encoder** (`Clip<h3>`)
- **Video VAE** (`Vae<h3>`)
- **Audio VAE** (`Vae<h3>`): Used when a reference carries sound.
- **latent** (`Latent<h3>`): The latent to sample (Empty MiniMax H3 latent): canvas and frame count.
- **references** (`Opaque<graft.core.h3_references>`)
- **text** (`String`, default "")
- **Frame guides** (`Opaque<graft.core.frame_guides>`, optional): Keyframe guides at frame 0 (first) and/or -1 (last) from Frame guide nodes: the clip starts and/or ends on them.
- **picture_size** (`String`, default match clip, advanced): The size picture references are encoded at. match clip shrinks them to the clip's pixel area (never enlarges); release uses a 2048 short edge as MiniMax does: more detail for clips at 768 and up, slower, and on small clips the picture can take over the first frames.

## Outputs

- **conditioning** (`Conditioning<h3>`)

Node type `graft.core@1.1/TextEncodeMiniMaxH3References`, category `conditioning/text-encode`.
