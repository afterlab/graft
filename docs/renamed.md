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
| `guidance_end` | `cfg_end` | Pixal3D shape latent, Pixal3D sparse structure, Pixal3D texture latent, TRELLIS.2 shape latent, TRELLIS.2 sparse structure, TRELLIS.2 texture latent |
| `guidance_rescale` | `cfg_rescale` | Pixal3D shape latent, Pixal3D sparse structure, Pixal3D texture latent, TRELLIS.2 shape latent, TRELLIS.2 sparse structure, TRELLIS.2 texture latent |
| `guidance_start` | `cfg_start` | Pixal3D shape latent, Pixal3D sparse structure, Pixal3D texture latent, TRELLIS.2 shape latent, TRELLIS.2 sparse structure, TRELLIS.2 texture latent |
| `guidance` | `cfg` | ACE-Step generate, Hunyuan3D paint, Hunyuan3D shape latent, Pixal3D shape latent, Pixal3D sparse structure, Pixal3D texture latent, SeedVR2 upscale image, SeedVR2 upscale video, TRELLIS.2 shape latent, TRELLIS.2 sparse structure, TRELLIS.2 texture latent |
| `image_encoder` | `clip_vision` | Image to video (HunyuanVideo 1.5) |
| `colour` | `color` | Join image and alpha |
| `control_video` | `control_frames` | Wan Fun control, Wan VACE |
| `precision` | `dtype` | MMAudio (sound for video), Separate stems (RoFormer) |
| `end` | `end_percent` | Deep shrink (SD 1.x, SDXL), Detail daemon, SLG (skip layer guidance) |
| `model` | `file` | Load ACE-Step 1.5 model, Load Stable Audio 3 model |
| `filename` | `filename_prefix` | Bake LoRAs into checkpoint, Compress and save, Merge checkpoints, Save layers as PSD |
| `model` | `folder` | Load ACE Flash model |
| `frame_rate` | `fps` | LTX duration from the prompt, Text encode (LTX-2.5) |
| `length` | `frames` | Empty latent (HunyuanVideo 1.5), Image to video (HunyuanVideo 1.5), SCAIL-2 animate, Wan Animate to video, Wan Animate-2 to video, Wan Fun control, Wan HuMo to video, Wan InfiniteTalk to video, Wan MAGREF reference to video, Wan VACE, Wan image to video, Wan sound to video |
| `video` | `frames` | SAM 3 track video |
| `picture_1` to `picture_3` | `image_1` to `image_3` | Text encode with pictures (MiniMax H3-Image edit) |
| `image1` to `image6` | `image_1` to `image_6` | Text encode with images (Qwen-Image 2.1) |
| `image_b` | `image_2` | Text encode (Krea 2 edit) |
| `keypoints` | `keypoint_image` | Apply InstantID (SDXL) |
| `keypoints` | `keypoint_image` | output of Apply InstantID (SDXL) |
| `kv_cache` | `kv_cache_device` | Load Wan Animate-2 model |
| `negative` | `negative_prompt` | ACE-Step plan and audio codes |
| `normalise` | `normalize` | Depth map (Depth Anything 3) |
| `pose_video` | `pose_frames` | SCAIL-2 animate |
| `ref_image` | `reference_image` | Wan Animate to video, Wan Animate-2 to video, Wan InfiniteTalk to video, Wan sound to video |
| `scores` | `scores_text` | output of Face similarity |
| `noise_seed` | `seed` | Super-resolution (HunyuanVideo 1.5) |
| `clip` | `segment` | Wan InfiniteTalk to video, Wan sound to video |
| `clips` | `segments` | output of Wan InfiniteTalk to video, Wan sound to video |
| `mode` | `shift_mode` | Set flow shift |
| `start` | `start_percent` | Deep shrink (SD 1.x, SDXL), Detail daemon, SLG (skip layer guidance) |
| `text_colour` | `text_color` | XY grid |
| `tile` | `tile_size` | Upscale with model |
| `upsampler` | `upscaler` | Latent upsample (HunyuanVideo 1.5) |
| `dtype` | `weight_dtype` | Apply ControlNet |
| `storage` | `weight_dtype` | Load FLUX 3 prompt upsampler, Load FLUX 3 text encoder, Load FLUX.2 klein text encoder, Load FLUX.2 text encoder, Load HunyuanVideo 1.5 text encoder, Load LLM (Qwen), Load LTX-2.5 text encoder, Load Wan text encoder, Load text encoder (Qwen3, Qwen-VL) |

## Choices

| Node and input | Before | Now |
|---|---|---|
| Model sampling override, `shift_mode` | `shift` | `sigma_shift` |
| Split detections, `order` | `left_to_right` | `left_right` |
| Split detections, `order` | `confidence` | `score` |

## Words on screen and in commands (0.1.1)

Only the words a person reads changed; no id did, so nothing in a workflow, script or plugin needs a change, and search finds a node by the old words too.

| Before | Now | Where |
|---|---|---|
| Style Model, CLIP Vision, CLIP Vision Output | Style model, CLIP vision, CLIP vision output | Apply style model, CLIP vision encode, Apply IP-Adapter |
| CFG Rescale | CFG rescale | Sampler, Sampler (advanced) |
| T5 Dtype, CLIP Text, T5 Text | T5 dtype, CLIP-L text, T5 text | Load FLUX.1 text encoders, Text encode (FLUX.1) |
| CLIP (the text encoder's port and type) | Text encoder | every node with a text encoder, Unload model, LoRA stack |
| Strength CLIP | Strength text encoder | Load LoRA |
| text encoder | Text encoder | Load MiniMax Music 3, MiniMax Music 3 generate |
| `graft models token clear`, `graft vars delete` | `graft models token remove`, `graft vars remove` | the old words stay as aliases, also `graft plugin remove` takes `clear` and `delete` |
| Delete (a variable), Clear (the Hugging Face token) | Remove | Preferences > Variables, Preferences > Models |

## Node types

| Before | Now |
|---|---|
| `graft.core/LoadDiffusionModel` | `graft.core/LoadFluxModel` (Load FLUX.1 model) |
| `graft.core/LoadKrea2` | `graft.core/LoadKrea2Model` (Load Krea 2 model) |
| `graft.core/LoadMiniMaxH3Image` | `graft.core/LoadMiniMaxH3ImageModel` (Load MiniMax H3-Image model) |
| `graft.core/LoadMiniMaxH3` | `graft.core/LoadMiniMaxH3Model` (Load MiniMax H3 model) |
| `graft.core/LoadQwenImage21` | `graft.core/LoadQwenImage21Model` (Load Qwen-Image 2.1 model) |
| `graft.core/LoadQwenImage` | `graft.core/LoadQwenImageModel` (Load Qwen-Image model) |
| `graft.core/LoadScail` | `graft.core/LoadScail2Model` (Load SCAIL-2 model) |
| `graft.core/LoadWanAnimate2` | `graft.core/LoadWanAnimate2Model` (Load Wan Animate-2 model) |
| `graft.core/LoadWanAnimate` | `graft.core/LoadWanAnimateModel` (Load Wan Animate model) |
| `graft.core/LoadWanFun` | `graft.core/LoadWanFunModel` (Load Wan Fun model) |
| `graft.core/LoadWanHuMo` | `graft.core/LoadWanHuMoModel` (Load Wan HuMo model) |
| `graft.core/LoadWanInfiniteTalk` | `graft.core/LoadWanInfiniteTalkModel` (Load Wan InfiniteTalk model) |
| `graft.core/LoadWan` | `graft.core/LoadWanModel` (Load Wan model) |
| `graft.core/LoadWanS2V` | `graft.core/LoadWanS2VModel` (Load Wan S2V model) |
| `graft.core/LoadWanVace` | `graft.core/LoadWanVaceModel` (Load Wan VACE model) |
| `graft.media/Trim` | `graft.media/TrimAudio` (Trim audio) |
| `graft.music/LoadAceFlash` | `graft.music/LoadAceFlashModel` (Load ACE Flash model) |
| `graft.music/LoadAceStep` | `graft.music/LoadAceStepModel` (Load ACE-Step 1.5 model) |
| `graft.music/LoadStableAudio3` | `graft.music/LoadStableAudio3Model` (Load Stable Audio 3 model) |

## CFG of Z-Image and Krea 2

The alphas counted the CFG of these two from 0, every other model from 1. Now all count from 1, so the number is one higher for the same picture.
Graft raises it when it opens a file that an alpha saved.

| Before | Now |
|---|---|
| CFG 0 (one pass, Z-Image Turbo and Krea 2 Turbo) | CFG 1 |
| CFG 3.5 (Krea 2 Raw) | CFG 4.5 |
| CFG 4 (Z-Image Base) | CFG 5 |

A workflow keeps the old loader and its old numbers when the CFG comes over a wire, or when Perp-Neg or Mahiro guidance reads the number. The
loader is then titled **Load Z-Image model (older CFG scale)** or **Load Krea 2 model (older CFG scale)**. To change such a workflow, place a new loader
and raise the CFG by 1. A value given with `--set` or `--input` to a file that an alpha saved counts as that file does.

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
