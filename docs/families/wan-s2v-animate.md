# Wan 2.2 S2V and Animate

Three Wan 2.2 14B models on the Wan 2.1 VAE (`wan21` latent, 4n+1 frames), each with its own loader and conditioning
node; text is umT5-XXL (Load Wan text encoder, Text encode (Wan)), sampling the shared Sampler.

- **S2V** (speech to video): a reference picture speaks a speech clip. wav2vec2-large features are injected after 12
  blocks; clips of 80 frames continue each other through 73 motion frames; an optional pose video drives the body.
- **Animate** (character animation and replacement): a character picture performs the motion of a driving clip (pose and
  face videos made from it), or replaces the person in it (background and person mask; the relight LoRA matches the
  light). 77-frame segments at the driving clip's frame rate, 30 fps at most.
- **Animate-2**: the motion of a driving clip is copied in context (no pose or face videos); 81-frame segments at 24 fps.

## Files

| Role | Where | Notes |
|---|---|---|
| S2V DiT | `diffusion_models/` | wan2.2_s2v_14B (bf16 or scaled fp8) |
| Speech encoder | `audio_encoders/` | wav2vec2-large English (single file, transformers names) |
| Animate DiT | `diffusion_models/` | wan2.2_animate_14B (bf16, int8 ConvRot, other quantised formats as stored) |
| Relight LoRA | `loras/` | wan2.2_animate_14B_relight_lora (Load LoRA) |
| Detector, pose model | `annotators/` | the release's yolov10m.onnx and ViTPose-H whole-body (`end2end.onnx` with its tensor files in one folder), or ViTPose-H in the two files Graft downloads (`vitpose_h_wholebody_model.onnx` and its data file, side by side) |
| SAM2 | `sams/` | sam2_hiera_large.pt of the release (read weights-only), or a transformers-named safetensors file |
| Animate-2 DiT | `diffusion_models/` | wan_animate_2 (bf16) |
| VAE, CLIP vision | `vae/`, `clip_vision/` | the Wan 2.1 VAE; CLIP ViT-H/14 for Animate and Animate-2 |

## Nodes

- **Load Wan S2V model**, **Wan sound to video** (reference picture, speech, optional pose video, `segment` index and the
  video so far for longer speech), **Wan S2V decode** (decodes behind the motion frames, appends, muxes the speech).
- **Load Wan Animate model**, **Wan Animate preprocess** (driving clip -> pose video, 512 x 512 face video and,
  with a SAM2 file, the person mask and background videos), **Wan Animate to video** (one segment: character, pose and
  face, optional background and mask for replacement, `segment` and `overlap` with the video so far), **Wan Animate
  decode** (drops the reference frame and the overlap, appends).
- **Load Wan Animate-2 model**, **Wan Animate-2 to video** (character, driving clip, reference prompt), decoded with Wan
  animate decode.

## Defaults

| Model | Shift | Steps | CFG | fps | Clip |
|---|---|---|---|---|---|
| S2V | 3 | 40 (UniPC) | 4.5 | 16 | 80 frames |
| Animate | 5 | 20 (DPM++) | 1 (above 1 only for expression control) | 30 | 77 frames, overlap 1 (or 5) |
| Animate-2 | 5 | 40 (DPM++) | 3 | 24 | 81 frames, overlap 1 |

Animate keeps a face when it has room: in a full-body shot at 832x480 (eyes about 16 pixels apart) clothes, hair and pose are kept
but the face changes while the person moves. Use a closer picture and driving clip, or a larger size.
The Animate prompt is the release's "视频中的人在做动作"; Animate-2's reference prompt "人物动作的参考视频". Examples:
`examples/wan22-s2v-14b.graft`, `examples/wan22-animate-14b.graft`; templates: Wan 2.2 S2V picture and speech
to video, Wan 2.2 Animate replace a character.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: S2V takes one picture and the asset's sound as the speech, Animate one character picture.

## Limits

- Sides must be multiples of 16. Long clips are several segments wired in sequence (each continues from the video so
  far); there is no automatic segment loop.
- Animate's pose retargeting (the release's `retarget_pose.py` with FLUX Kontext edits) is not ported: the driving pose
  is used as it is, fitted to the size (bars only when more than 5 % of a side would be cut).
- Animate-2 keeps every layer's reference keys and values for a segment (about 27 GB in bf16 at 832x480 x 81 frames);
  `kv_cache_device cpu` keeps them in RAM at the cost of transfers. No LoRA vocabulary for Animate-2.
- No inpainting.

## Measured for 0.1.0

Animate in int8, S2V in fp8, umT5-XXL in fp8. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory |
|---|---|---|---|
| [Wan 2.2 Animate replace a character](../../assets/templates/wan22-animate-replace.graft) | 832x480, 77 frames | 404 s (364 s)\* | 19.4 GB |
| [Wan 2.2 S2V picture and speech to video](../../assets/templates/wan22-s2v-speech-to-video.graft) | 832x480, 77 frames | 19 min (18 min)\* | 20.8 GB |
| [Wan 2.2 Animate a character](../../examples/wan22-animate-14b.graft) | 832x480, 77 frames | 370 s (349 s)\* | 19.9 GB |
| [Wan 2.2 S2V picture and speech to video, 3 seconds](../../examples/wan22-s2v-14b.graft) | 832x480, 45 frames | 308 s (298 s)\* | 20.5 GB |
