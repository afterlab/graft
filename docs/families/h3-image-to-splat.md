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
  Train splat at the authors' settings (MCMC, SH 1, at most 450,000 Gaussians) but for the steps, 3,000 for their 30,000. It saves the
  base splat, its cameras, the clean picture, the face crop, head grid and body sheet, the orbits and a turn.
- Template **H3 Image to Splat polish on redrawn rings** (`assets/templates/h3-splat-polish.graft`): the splat rendered along its four
  orbits and a close, waving ring of the head (124 frames each at 0.9 MP of the clean picture); each ring redrawn at 2 MP by Relay hires
  (Ref2VA with the DMAD LoRA at 0.8, the face crop, head grid and body sheet as references, 3 steps from 0.82, 0.85 for the head),
  scaled back to the ring size, re-matted, and Fine-tune splat on them (3,000 steps for the authors' 30,000, at most 650,000 Gaussians). Its
  example inputs are a small splat of the example turntable figure (`examples/input/h3-splat-*`); give it stage 1's saved files.
- Template **H3 Image to Splat in one click, base and polish** (`assets/templates/h3-image-to-splat-one-click.graft`): both stages in
  one run, as the authors' 1-click workflow.

Solve cameras joins the orbits at the first one's size, as the authors' solver does, so the templates scale the RelayVSR orbits to
the eye orbit's size before they are matted; the mattes are then made at that size too.

The authors solve 170 frames of the four orbits. Graft's templates solve 124 (`max_frames` on Solve cameras), because 170 do not
fit a 24 GB card in Graft's solver; training only uses the solved frames.

## Memory

The H3 models stream from their files, so the largest single step on the card is Solve cameras: every solved frame goes through the
network at once. On the four orbits (736 x 1344):

| `max_frames` | Peak on the card | Fits a card of |
|---|---|---|
| 170 (the authors') | ran out of memory on 24 GB | - |
| 124 (the templates') | 16.1 GB | 16 GB (limited to 16 GB, tested), 24 GB |
| 72 | 10.5 GB | 12 GB (limited, tested) |
| 36 | 7.8 GB | 8 GB (limited, tested) |

At 124 frames a card limited to 12 GB ran out of memory. Only the solve was run at these limits, on a 24 GB card with PyTorch held to
the smaller size; the H3 and RelayVSR steps and the trainings were not run on less than 24 GB. Training on fewer frames gives a less
sharp splat. Solve cameras also needs up to 22 GB of system memory, for it holds the four orbits' frames twice.

Relay hires at 1056 x 1888 with 124 frames is some 77,000 rows with the DMAD LoRA beside the layers. It sends the wide layers of the
transformer through in pieces, and took 17.8 GB at its peak with half of the blocks streamed. The second training took 3.2 GB at its
650,000 Gaussians.

## Time

The templates train 3,000 steps in both trainings; the authors use 30,000. As shipped, the one-click template takes about 3.5 hours,
an estimate put together from these parts:

| Part | Time | How it is known |
|---|---|---|
| Pictures, orbits, RelayVSR, rings and mattes | 2.1 hours | measured |
| Coarse splat, 6,000 steps | about half an hour | estimated from a run before training was made faster |
| Train splat, 3,000 steps | about 20 minutes | estimated: 70 minutes before training was made faster, and the fine-tune became about four times faster |
| Fine-tune splat, 3,000 steps | about 27 minutes | estimated from the first 3,000 steps of a longer run, which took 26 minutes |

A step's time follows the (pixel, Gaussian) pairs in its picture, about 1.6 seconds for a billion. The fine-tune starts at 123,000
Gaussians and about 0.4 seconds a step and is at about 0.7 seconds after 3,000 steps. In a longer run it reaches its 650,000 Gaussians
after some 3,700 steps, and then takes about 0.87 seconds a step.

**Training steps** and **Fine-tune steps** are inputs of the templates, and anyone can raise them, to the authors' 30,000 or beyond. Fine-tuning
with 10,000 steps took 2.0 hours, and with 10,000 in both the one-click template takes about 6 hours by the same estimate. With 30,000 the
fine-tune alone would take about 7. What more steps gave in our test is under [Proof](#proof).

What depends on the number of steps follows it. The centres' learning rate falls to 1% over the run, and Gaussians are moved and added until
80% of it (step 2,400 of 3,000). The rest starts at a fixed step, for which 3,000 steps leave room: growth at step 500 (200 in the
fine-tune) and, in the base training only, the cameras' refinement at 500 and the first degree of spherical harmonics at 1,000. The runs
under [Proof](#proof) had the same schedule.

## Proof

The authors' example picture (`frieren`) through the one-click workflow on a 24 GB card, with both trainings at the templates'
3,000 steps; the orbits were filmed in one run, and the rest was run from its saved orbits.

- The clean picture and the four orbits show the same character from every side, from below and from straight above. H3-Image left out
  the staff and the halo of the input picture, which the authors' result keeps.
- The base splat is whole from all sides and from above, and soft: 16.5 dB PSNR on the 41 frames held out from its training (21.4 dB on
  the trained ones), 123,000 Gaussians.
- The polished splat is clearly sharper: the face has eyes, and the collar, the striped shirt and the gold hems are drawn. It has 25.8 dB on
  the 52 frames held out from the redrawn rings, where the base splat has 21.5 dB, and 177,000 Gaussians.
- Beside the authors' published turn it is softer, in the hair, the hands and the hems most, at a tenth of their steps. Seen from
  straight below, outside the filmed orbits, it is murky.
- The fine-tune run again from the same base splat and rings with 10,000 steps gave 26.2 dB on the same 52 frames, 0.4 dB more, and
  257,000 Gaussians. Side by side the two are nearly the same: the eyes and ears are a little crisper, and it is still softer than the
  authors' turn.
- The base training was only run with 3,000 steps, and neither training was ever run with the authors' 30,000.

## Limits

- One subject, drawn in a style H3 keeps from every side; the views it invents for the back and the top are guesses, guided by the
  coarse splat's depth.
- Long: see [Time](#time). A lower cap shortens the trainings.
- 3,000 training steps, where the authors use 30,000: what a run at theirs looks like is not known.
- The one-click template has run from start to end in one go only at a small size (22 frames, small pictures, 200 steps); it has
  never run in one go at full size.
- The authors' tiny assist VAE and TAE latent decoder are not used: Relay hires encodes with the H3 video VAE.

## Checked

`python -m unittest test_h3_image_to_splat` in `python/graft-worker/tests`: the keyframe rows of a Ref2VA run (where they sit and on
which clock), the guides' checks, the window plan against the authors' (and windowed attention equal to a masked full attention), the
relay hires steps (frames upscaled in batches of eight and sized, keyframes of another size dropped, the sound kept), RelayVSR's detail,
the cameras file, and the templates against the packs (nodes, versions, inputs, limits, the authors' settings, the 3,000 steps
and the schedule they give).
`python -m graft_core_dev.check_family h3` runs Ref2VA with guides and relay hires (windowed and full) on tiny weights, and
`check_family h3_image` the four-picture edit.
