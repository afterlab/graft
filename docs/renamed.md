# Names that changed in 0.1.0

Until 0.1.0 one thing could have several names. This page lists every name that changed, for a workflow you read as text, a script with
`--set` or an agent's notes. You do not have to change anything: Graft takes the old names everywhere, and writes the new ones when it saves.
To rewrite a file without opening it:

```sh
graft graph migrate my-workflow.graft
```

From 0.1.0 on a name changes only together with such an alias ([the promise](contracts/README.md#compatibility-in-01x)).

## Inputs and outputs

| Before | Now | Nodes |
|---|---|---|
| `alpha1` to `alpha6` | `alpha_1` to `alpha_6` | Text encode with images (Qwen-Image 2.1) |
| `blend` | `blend_frames` | RelayVSR upscale video |
| `blend_mode` | `blend` | Blend images |
| `guidance` | `cfg` | ACE-Step Generate |
| `colour` | `color` | Join image and alpha |
| `control_video` | `control_frames` | Wan Fun control, Wan VACE |
| `precision` | `dtype` | MMAudio (sound for video), Separate stems (RoFormer) |
| `end` | `end_percent` | Deep Shrink, Detail Daemon, SLG (skip layer guidance) |
| `filename` | `filename_prefix` | Bake LoRAs into checkpoint, Compress and save, Merge checkpoints, Save layers as PSD |
| `frame_rate` | `fps` | LTX duration from the prompt, Text encode (LTX-2.5) |
| `length` | `frames` | Empty latent (HunyuanVideo 1.5), Image to video (HunyuanVideo 1.5), SCAIL-2 animate, Wan Fun control, Wan HuMo to video, Wan InfiniteTalk to video, Wan MAGREF reference to video, Wan VACE, Wan animate to video, Wan animate-2 to video, Wan image to video, Wan sound to video |
| `video` | `frames` | SAM 3 track video |
| `picture_1` to `picture_3` | `image_1` to `image_3` | Text encode with pictures (MiniMax H3-Image edit) |
| `image1` to `image6` | `image_1` to `image_6` | Text encode with images (Qwen-Image 2.1) |
| `image_b` | `image_2` | Text encode (Krea 2 edit) |
| `keypoints` | `keypoint_image` | Apply InstantID |
| `keypoints` | `keypoint_image` | output of Apply InstantID |
| `kv_cache` | `kv_cache_device` | Load Wan Animate-2 model |
| `normalise` | `normalize` | Depth map (Depth Anything 3) |
| `pose_video` | `pose_frames` | SCAIL-2 animate |
| `ref_image` | `reference_image` | Wan InfiniteTalk to video, Wan animate to video, Wan animate-2 to video, Wan sound to video |
| `scores` | `scores_text` | output of Face Similarity |
| `noise_seed` | `seed` | Super-resolution (HunyuanVideo 1.5) |
| `clip` | `segment` | Wan InfiniteTalk to video, Wan sound to video |
| `clips` | `segments` | output of Wan InfiniteTalk to video, Wan sound to video |
| `start` | `start_percent` | Deep Shrink, Detail Daemon, SLG (skip layer guidance) |
| `text_colour` | `text_color` | XY grid |
| `tile` | `tile_size` | Upscale with model |
| `dtype` | `weight_dtype` | Apply ControlNet |
| `storage` | `weight_dtype` | Load FLUX 3 prompt upsampler, Load FLUX 3 text encoder, Load FLUX.2 klein text encoder, Load FLUX.2 text encoder, Load HunyuanVideo 1.5 text encoder, Load LLM, Load LTX-2.5 text encoder, Load Wan text encoder, Load text encoder |

## Choices

| Node and input | Before | Now |
|---|---|---|
| Split detections, `order` | `left_to_right` | `left_right` |
| Split detections, `order` | `confidence` | `score` |

## Node types

| Before | Now |
|---|---|
| `graft.media/Trim` | `graft.media/TrimAudio` (Trim audio) |

## Older nodes that still run

These pass files or loose frames. Add Node no longer offers them; a saved workflow runs them as before.

| Node | Use instead |
|---|---|
| Load audio (file), `LoadAudio` | Load audio, whose sound every audio node takes (Audio info tells its rate, channels and length) |
| Load video (file), `LoadVideo` | Load video, then Video frames for its pictures, frame rate and sound |
| Preview audio (file), `PreviewAudio` | Preview audio, which takes the sound itself |
| Preview video (file), `PreviewVideo` | Video from frames, then Preview video |
| Save audio (file), `SaveAudio` | Save audio, which takes the sound itself |
| Save video (file), `SaveVideo` | Video from frames, then Save video |
