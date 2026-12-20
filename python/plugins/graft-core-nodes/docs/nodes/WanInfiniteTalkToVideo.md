# Wan InfiniteTalk to video

Talking-video conditioning for InfiniteTalk / MultiTalk, one segment, frames long at 25 fps: the reference picture (or, for video dubbing, the reference video's frame at the clip's start) as the start frame and CLIP features, the speech's wav2vec2 features (chinese-wav2vec2-base) for the clip's frames, a second speaker with an InfiniteTalk multi or MultiTalk file, and, to continue a longer video, the video so far (its last motion frames start the clip). The negative side gets silence; the Sampler's CFG is the text guidance, audio guidance mixes in one more pass (the prompt's negative with the speech). Decode with Wan InfiniteTalk decode; segments tells how many segments the speech fills.

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **VAE** (`Vae<A>`)
- **CLIP vision** (`ModelFile<clip_vision>`): CLIP ViT-H/14 (clip_vision_h).
- **audio_encoder** (`ModelFile<audio_encoder>`): chinese-wav2vec2-base (the release's speech encoder; transformers names, one file).
- **Speech** (`Audio`): Person 1's speech (any language; 16 kHz mono after loudness normalisation).
- **Speech (person 2)** (`Audio`, optional): A second speaker (needs the multi file): person 1 is on the left, person 2 on the right unless masks say otherwise.
- **Reference image** (`Image`, optional)
- **Reference video** (`Video`, optional): Video dubbing: each clip's conditioning frame is this video's frame at the clip's start (25 fps timeline).
- **previous_video** (`Video`, optional): The video so far (Wan InfiniteTalk decode of the clips before): continue it.
- **segment** (`Int`, default 0): Which segment of the speech; segment k starts k x (frames - motion frames) frames in.
- **width** (`Int`, default 832)
- **height** (`Int`, default 480)
- **frames** (`Int`, default 81): Frames per segment (4n+1; the release uses 81).
- **Audio guidance** (`Float`, default 4.0): The release: 4 with text guidance (Sampler CFG) 5; with a step-distillation LoRA, CFG 1 and audio guidance 2.
- **mode** (`String`, default infinitetalk, advanced): infinitetalk: each clip keeps the reference frame; multitalk: a clip is conditioned on the last frames of the video so far.
- **motion_frames** (`Int`, default 0, advanced): Frames a clip takes over from the video so far (4n+1); 0: 9 for infinitetalk, 25 for multitalk.
- **audio_order** (`String`, default together, advanced): Two speakers: their speech as given (together) or person 2's after person 1's.
- **mask_1** (`Mask`, optional, advanced): Person 1's region in the reference picture (two speakers).
- **mask_2** (`Mask`, optional, advanced): Person 2's region in the reference picture (two speakers).

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **latent** (`Latent<A>`)
- **segments** (`Int`)
- **audio** (`Audio`)

Node type `graft.core@1.1/WanInfiniteTalkToVideo`, category `conditioning/video`.
