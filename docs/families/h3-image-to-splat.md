# H3 Image to Splat (one picture to a full-sphere Gaussian splat)

Graft runs tazmannner's [H3 Image to Splat](https://github.com/tazmannner/H3-Image-to-Splat) workflows (MIT): from one picture of a
character to a [Gaussian splat](../gaussian-splats.md) that can be looked at from every side, from 45 degrees under it to straight
above. MiniMax H3-Image and MiniMax H3 ([family page](minimax-h3.md)) draw the views, BiRefNet mattes them, Depth Anything 3 finds
their cameras and Graft's splat training ([family page](splat-training.md)) fits the splat; a second stage redraws the splat's own
renders sharper and fine-tunes it on them.

## Files

Nothing of its own besides two small files; the rest are those of the families it uses.

- MiniMax H3-Image (w4a8 or int8) and its VAE; MiniMax H3 FL2VA and Ref2VA (Q4_K GGUF or int8), the H3 video and audio VAEs and the
  Qwen3-VL-32B text encoder: see [MiniMax H3](minimax-h3.md).
- BiRefNet (`graft.detect`) for the mattes, DA3-LARGE-1.1 for the cameras ([splat training](splat-training.md)), RelayVSR x2 and its
  x2 decoder for the guided orbits ([RelayVSR](relayvsr.md)).
- The DMAD 4-step LoRA for MiniMax H3 (`minimax_h3_DMAD_4step_full_lora_avg_rank_39_bf16.safetensors`, 367 MB, Kijai/MiniMax-H3-experimental,
  placed in `loras`): its repository states no licence; it is made from MiniMax H3, so the MiniMax H3 Community License is assumed.
- Real-ESRGAN x2plus (`RealESRGAN_x2plus.pth`, 67 MB, xinntao/Real-ESRGAN release v0.2.1, BSD-3-Clause, placed in
  `upscale_models`) for the second stage's upscale.

Both are declared in `graft.mesh3d`, so a template that misses them offers them on its nodes.

## Nodes

The workflows run on Graft's nodes; what they needed beyond them:

| Node | What it does |
|---|---|
| Text encode with references (MiniMax H3 Ref2VA), input **Frame guides** (1.1) | keyframe guides (Frame guide, role keyframe) at the first and the last frame of a Ref2VA clip, as ComfyUI's MiniMax H3 Add guide gives them: the guide picture is encoded at the clip's size, noised to t = 0.999 and packed after the text on the clip's grid, at the clip's first time or 5/3 of its frames later. Without guides the node is as before |
| Text encode with pictures (MiniMax H3-Image edit), **Picture 4** (1.2) | up to four pictures; the orbit anchors are redrawn from three views and a guide still |
| Relay hires (MiniMax H3), new | a take redrawn at a larger size: its frames upscaled (Real-ESRGAN, then area to the size; Lanczos without a model), encoded and redrawn in a few low-noise steps (from 0.82, euler) with the take's conditioning and its sound kept; a temporal window (each chunk of 4 latent frames sees 4 on either side and every 8th) keeps 2 MP affordable. Keyframes of the take's size are dropped |
| RelayVSR upscale video, input **detail** (1.2) | how much of what the decoder adds over a bicubic upscale is kept (ComfyUI's VSRDecode detail); 1 is as before |
| Save cameras, Load cameras, new | the cameras of a run as a `.cameras.safetensors` file (poses, intrinsics, size, videos, solved frames), so stage 2 can run on its own |

The authors' beta57 schedule (beta, a = 0.5, b = 0.7, 20 steps) is given to the samplers as a Custom sigmas list.

## Workflows

- Template **H3 Image to Splat full-sphere base from one picture** (`assets/templates/h3-image-to-splat.graft`): the picture at 2 MP
  redrawn on a floorless, shadowless grey void (H3-Image edit, 6 steps); an eye-level 360 orbit of 124 frames at 1 MP that starts and
  ends on it (FL2VA, beta57, 20 steps); BiRefNet mattes, Solve cameras and a 6,000-step coarse splat; the depth-clay guides (high +45,
  overhead +65 to +84, under -42) and the four reference views; for each guide an anchor (H3-Image edit of the front, right and back
  views with the guide's first frame), a guided orbit at 0.5 MP (Ref2VA, the four views as Pictures 1 to 4, the guide as Video 1, the
  anchor as keyframes at the first and the last frame, beta57) and RelayVSR x2 (detail 0.5); then Solve cameras on the four orbits and
  Train splat at the authors' settings (MCMC, SH 1, 30,000 steps, at most 450,000 Gaussians). It saves the base splat, its cameras,
  the clean picture, the face crop, head grid and body sheet, the orbits and a turn.
- Template **H3 Image to Splat polish on redrawn rings** (`assets/templates/h3-splat-polish.graft`): the splat rendered along its four
  orbits and a close, waving ring of the head (124 frames each at 0.9 MP of the clean picture); each ring redrawn at 2 MP by Relay hires
  (Ref2VA with the DMAD LoRA at 0.8, the face crop, head grid and body sheet as references, 3 steps from 0.82, 0.85 for the head),
  scaled back to the ring size, re-matted, and Fine-tune splat on them (30,000 steps, at most 650,000 Gaussians). Its example inputs
  are a small splat of the example turntable figure (`examples/input/h3-splat-*`); give it stage 1's saved files.
- Template **H3 Image to Splat in one click, base and polish** (`assets/templates/h3-image-to-splat-one-click.graft`): both stages in
  one run, as the authors' 1-click workflow.

Solve cameras joins the orbits at the first one's size, as the authors' solver does, so the templates scale the RelayVSR orbits to
the eye orbit's size before they are matted: the same frames reach training, and the worker holds half the memory.

## Memory

Measured in the proof run below.

## Proof

See below.

## Limits

- One subject, drawn in a style H3 keeps from every side; the views it invents for the back and the top are guesses, guided by the
  coarse splat's depth.
- Long: many minutes of video sampling, and two trainings of 30,000 steps on Graft's pure PyTorch rasteriser (no CUDA kernels).
  Fewer steps or a lower cap shorten them.
- The authors' tiny assist VAE and TAE latent decoder are not used: Relay hires encodes with the H3 video VAE.

## Checked

`python -m unittest test_h3_image_to_splat` in `python/graft-worker/tests`: the keyframe rows of a Ref2VA run (where they sit and on
which clock), the guides' checks, the window plan against the authors' (and windowed attention equal to a masked full attention), the
relay hires steps (frames upscaled in batches of eight and sized, keyframes of another size dropped, the sound kept), RelayVSR's detail,
the cameras file, and the templates against the packs (nodes, versions, inputs, limits, the authors' settings).
`python -m graft_core_dev.check_family h3` runs Ref2VA with guides and relay hires (windowed and full) on tiny weights, and
`check_family h3_image` the four-picture edit.
