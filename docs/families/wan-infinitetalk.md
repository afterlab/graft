# InfiniteTalk and MultiTalk

Audio-driven talking video on Wan 2.1 I2V 14B (MeiGen-AI, Apache-2.0): a picture, or a video to dub, speaks a speech
clip; MultiTalk and the InfiniteTalk multi file also do two speakers. The Wan 2.1 I2V 14B DiT gets an audio branch:
per latent frame, 32 tokens per speaker made from chinese-wav2vec2-base features of the frames around it, attended to by
that frame's video tokens in every block (between the text cross-attention and the feed-forward). With two speakers each
video token is placed on a label axis by how much it looks at each speaker's region of the first frame, so each voice
drives its own face. Family `wan21.infinitetalk` (the Wan 2.1 VAE latent, 4n+1 frames); text is umT5-XXL (Load Wan text
encoder, Text encode (Wan)), sampling the shared Sampler.

## Files

| Role | Where | Notes |
|---|---|---|
| Wan DiT | `diffusion_models/` | Wan 2.1 I2V 14B, 480p or 720p (bf16, fp16, scaled fp8, GGUF, other quantised formats as stored) |
| Audio branch | `model_patches/` | InfiniteTalk single (one speaker) or multi (two), MultiTalk; fp32, fp16 or fp8 as stored (about 2.5 G parameters) |
| Speech encoder | `audio_encoders/` | chinese-wav2vec2-base (transformers names, one safetensors file) |
| VAE, CLIP vision | `vae/`, `clip_vision/` | the Wan 2.1 VAE; CLIP ViT-H/14 |

A Wan file with the audio branch merged in loads without the separate file.

## Nodes

- **Load Wan InfiniteTalk model**: the Wan file plus the InfiniteTalk / MultiTalk file; weight dtype, memory mode and
  VRAM budget as Load Wan model.
- **Wan InfiniteTalk to video**: one clip. Reference picture (or reference video for dubbing: each clip's conditioning
  frame is the video's frame at the clip's start), speech (and a second speech for two speakers, side by side or one
  after the other; regions from two masks, else the left and right halves), `segment` and the video so far to continue.
  Audio guidance is set here; the Sampler's CFG is the text guidance. Outputs the conditioning, the clip's latent (its
  first frames, the start picture or the motion frames, are kept), `segments` (how many clips the speech fills) and the
  speech to mux.
- **Wan InfiniteTalk decode**: decodes the clip, drops the motion frames of a continuing clip, appends it to the video so
  far, cuts the video to the speech and muxes it.

Modes: `infinitetalk` keeps the reference frame in every clip and continues from the last 9 frames; `multitalk`
conditions a clip on the last 25 frames of the video so far (MultiTalk's own streaming).

## Defaults

| Shift | Steps | Text guidance (CFG) | Audio guidance | fps | Clip |
|---|---|---|---|---|---|
| 7 (11 suits 720p) | 40 (Euler) | 5 | 4 | 25 | 81 frames, 9 motion frames |

With a step-distillation LoRA (Load LoRA on the model) the release uses CFG 1 and audio guidance 2 at 4 to 8 steps; CFG 1
runs two passes per step (the prompt with and without the speech), above 1 three (no extra pass when the two guidances
are equal). Example: `examples/wan21-infinitetalk-14b.graft` (two clips); template: Wan 2.1 InfiniteTalk picture and
speech to video.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: InfiniteTalk takes one picture, and the sound of the asset as the speech of the first speaker (a second one as the second speaker's).

## Limits

- Sides must be multiples of 16; a long speech is several clips wired in sequence (no automatic loop).
- Not ported: the release's per-clip colour correction against the reference (a colour-match node can follow), TeaCache
  and APG (Graft's own step cache and APG guider apply), the optimum-quanto int8 / fp8 checkpoints, text-to-speech.
- One or two speakers.

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory |
|---|---|---|---|
| [Wan 2.1 InfiniteTalk picture and speech to video](../../assets/templates/wan21-infinitetalk-talking-video.graft) | 832x480, 81 frames | 31 min (30 min)\* | 21.1 GB |
| [Wan 2.1 InfiniteTalk picture and speech to video, two clips](../../examples/wan21-infinitetalk-14b.graft) | 832x480, 153 frames | 31 min (30 min)\* | 21.5 GB |
