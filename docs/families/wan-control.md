# Wan Fun Control, Fun Control-Camera, SCAIL-2 and VACE

Controlled Wan video on the Wan family's network (see [wan.md](wan.md)), each with its own loader and conditioning node.
Text (umT5-XXL, **Text encode (Wan)**), **Load VAE**, **Sampler**, **VAE decode video** and **Load LoRA** are the shared
nodes.

## Wan 2.2 Fun (aigc-apps/VideoX-Fun, Apache-2.0)

| Network | Input channels | Latent | Extra tensors |
|---|---|---|---|
| Fun Control 5B | 148: noisy 48 + control 48 + mask 4 + masked video 48 | Wan 2.2 VAE (`wan22`) | `ref_conv` |
| Fun Control A14B (high / low noise) | 52: 16 + 16 + 4 + 16 | Wan 2.1 VAE (`wan21`) | `ref_conv` |
| Fun Control-Camera 5B | 100: 48 + 4 + 48 | `wan22` | `control_adapter` (unshuffle 16) |
| Fun Control-Camera A14B (high / low noise) | 36: 16 + 4 + 16 | `wan21` | `control_adapter` (unshuffle 8) |

- **Load Wan Fun model** (`LoadWanFunModel`): the file's layout is read from its shapes. A14B: wire the high-noise expert to
  the Sampler's `model`, the low-noise one to `model_2` (hand-off at model time 0.9); `expert` overrides the file name.
- **Wan Fun control** (`WanFunControl`), on both prompts: `control_frames` (one control picture per frame: depth, pose,
  canny, lines ... from the preprocessors; the last is held when there are fewer), `start_image` / `end_image` (the
  frames the clip starts / ends on; on 5B the start picture is latent frame 0, kept clean), `reference_image` (Fun
  Control: the look to follow, one more token frame before the clip; a zero latent when absent, as upstream), `camera`
  (Control-Camera: a trajectory). What the loaded network does not read is ignored.
- **Wan Fun camera** (`WanFunCamera`): a preset move (pan up / down / left / right, zoom in / out, rotate clockwise /
  anticlockwise, static), or two at once, reached at the end of the clip at speed 1, as a trajectory (JSON rows of fx fy
  cx cy 0 0 and a 3 x 4 world-to-camera matrix, the layout VideoX-Fun's camera nodes pass; hand-written trajectories
  work too). The network turns it into Plücker rays one latent frame at a time.
- Defaults (VideoX-Fun's Wan 2.2 Fun examples): Euler at shift 5, guidance 6, 40-50 steps; the template uses guidance 4,
  because 6 burns bright colours when the prompt alone sets the look; 24 fps (5B), 16 fps (A14B);
  sides multiples of 32 (5B) or 16 (A14B).
- Not supported: Fun InP files (first / last frame: use Wan image to video, FLF2V), LoRAs on Fun files (Load LoRA's Wan
  index does not read them yet).

## SCAIL-2 (zai-org/SCAIL-2, code Apache-2.0)

Character animation and replacement on Wan 2.1 14B: the reference picture is one more frame before the clip, the pose
video's latent (at half size) is extra tokens, and colour-coded masks tie characters to motions.

- **Load SCAIL-2 model** (`LoadScail2Model`): fp16, scaled fp8, int8 / ConvRot int8, nvfp4 / mxfp8 mixes and GGUF stay as
  stored. The DPO and relight LoRAs load with **Load LoRA**.
- **SCAIL-2 animate** (`ScailAnimate`), on both prompts: `reference_image`, `pose_frames` with `driving_person` (the
  driving clip's own frames and the person on each of them, from **Remove background**: SCAIL-2's recommended way), or
  `pose_frames` alone (pose pictures of the clip, e.g. **OpenPose (DWPose)** on its frames, or SCAIL-2's own pose renders),
  `clip_vision` (CLIP ViT-H), `character_mask` (the character on the reference picture, from Remove background), and
  `replace` (the character takes the place of the person in the driving clip and keeps its background; needs
  `driving_person`). Colour-coded pictures can be wired instead of the two masks: `reference_mask` and `driving_mask`.
- Mask colours (SCAIL-2's README): black = the background there must not show, white = it shows, a colour (red, green,
  blue, yellow, magenta, cyan) = a character; the same colour in both masks ties a character to a motion.
- Defaults (SCAIL-2's generate.py): UniPC at shift 3, guidance 5, 40 steps, empty negative prompt, 16 fps; sides
  multiples of 32 (704 or 512 high recommended).
- Extra references (`extra_references`, advanced; SCAIL-2 calls them beta): more pictures of the character(s), one
  latent frame each before the reference, each with its mask (`extra_masks`, or colour-coded `extra_reference_masks`).
- Long clips go segment by segment, as SCAIL-2 samples them (81 frames, 5 shared): the next segment's animate takes the
  previous segment's decoded frames as `history` (its last `overlap` frames, 4n+1, stay clean at the start) and
  `pose_start` = the previous segment's pose_start + frames - overlap; **Trim video** drops the first `overlap` frames of
  each later segment and **Concat videos** joins them (`examples/wan21-scail2-long.graft`).
- Limits: a DWPose drawing is not SCAIL-2's own 3D pose render and follows faces less well than the driving clip itself;
  a pose render made elsewhere can be wired as `pose_frames`. A small face that moves fast can lose its features for some
  frames: let the person fill the frame.

## Wan VACE (ali-vilab/VACE and VideoX-Fun, Apache-2.0)

Reference pictures and a control video on Wan 2.1 VACE 1.3B / 14B and the Wan 2.2 VACE Fun A14B experts. A VACE file is
a Wan T2V network plus the VACE branch (`vace_patch_embedding` and 15 `vace_blocks` on 1.3B, 8 on 14B / A14B), whose
hints are added to every second (1.3B) or fifth (14B, A14B) network block.

- **Load Wan VACE model** (`LoadWanVaceModel`): fp16 / bf16, scaled fp8 and GGUF stay as stored. A file whose name says
  high_noise / low_noise (or Wan 2.2) is a Wan 2.2 VACE Fun A14B expert: wire the high-noise one to the Sampler's
  `model` and the low-noise one to `model_2` (hand-off at model time 0.875); `expert` overrides the name. Each expert
  runs its own VACE branch.
- **Wan VACE** (`WanVace`), on both prompts, with the Wan 2.1 VAE: `reference_image` (pictures whose subject, character
  or style the clip takes; each picture of the batch is one reference, up to 4, fitted on white as the reference
  pipeline does, or cropped), `control_frames` (pose, depth, lines, gray scale, a layout ... one picture per frame;
  fewer than the clip: the rest is gray, no control), `strength` (the context scale). The latent has one frame per
  reference before the clip; **Wan VACE trim references** (`WanVaceTrimLatent`) drops them after sampling, before
  **VAE decode video**. Chain Wan VACE to stack contexts (same number of references).
- Defaults: Wan 2.1 VACE UniPC at shift 16, guidance 5, 50 steps (Wan2.1 generate.py); Wan 2.2 VACE Fun A14B Euler at
  shift 12, guidance 5, 50 steps (VideoX-Fun); 16 fps; sides multiples of 16.
- Not exposed: VACE's masked modes (inpainting, outpainting, first-frame extension); there is no mask input. LoRAs on
  VACE files (Load LoRA's Wan index does not read them yet).

## Templates and examples

Templates: Wan 2.2 Fun Control video to video (`wan22-fun-control`), Wan 2.1 SCAIL-2 character animation (`scail2-animate`),
Wan 2.1 VACE reference and motion to video (`wan-vace`).
Examples: `examples/wan22-fun-control-5b.graft` (a depth video made from one still), `examples/wan21-scail2-animate.graft`,
`examples/wan21-scail2-long.graft` (61 frames in two segments), `examples/wan21-vace-1.3b.graft` (a still as reference and
its depth video as control), `examples/wan22-fun-vace-a14b.graft` (a character picture moving as a pose video shows).

No watermark is applied by any of these upstream pipelines, so Graft adds none.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: VACE takes up to four pictures (several become one batch, padded white to the output size), SCAIL-2 and Animate one character picture. Extra SCAIL-2 references need masks and are wired by hand.

## Measured for 0.1.0

Fun Control 5B in bf16, umT5-XXL in fp8. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory |
|---|---|---|---|
| [Wan 2.1 SCAIL-2 character animation](../../assets/templates/scail2-animate.graft) | 896x512, 81 frames | 33 min (32 min)\* | 22.1 GB |
| [Wan 2.1 VACE reference and motion to video](../../assets/templates/wan-vace.graft) | 832x480, 81 frames | 339 s (323 s)\* | 9.8 GB |
| [Wan 2.2 Fun Control video to video](../../assets/templates/wan22-fun-control.graft) | 1280x704, 81 frames | 234 s (209 s)\* | 14.1 GB |
| [Wan 2.1 SCAIL-2 character animation, 2 seconds](../../examples/wan21-scail2-animate.graft) | 704x704, 33 frames | 576 s (562 s)\* | 18.7 GB |
| [Wan 2.1 SCAIL-2 character animation, long clip](../../examples/wan21-scail2-long.graft) | 704x704, 61 frames | 19 min (19 min)\* | 18.7 GB |
| [Wan 2.1 VACE reference and depth to video](../../examples/wan21-vace-1.3b.graft) | 832x480, 33 frames | 81 s (53 s)\* | 10.9 GB |
| [Wan 2.2 Fun Control depth to video](../../examples/wan22-fun-control-5b.graft) | 832x480, 33 frames | 45 s (20 s)\* | 20.6 GB |
| [Wan 2.2 VACE reference and pose to video](../../examples/wan22-fun-vace-a14b.graft) | 832x480, 33 frames | 286 s (262 s)\* | 20.4 GB |
