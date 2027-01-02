# Splat training (Depth Anything 3 cameras, MCMC 3DGS)

Graft trains a [Gaussian splat](../../../../docs/gaussian-splats.md) from the frames of a video that circles one subject, the way the ComfyUI-H3-Splat
workflow does: **Solve cameras (Depth Anything 3)** finds every frame's camera and depth in one frame of reference, **Train splat** fits
3D Gaussians to the frames with gsplat's MCMC strategy, and the splat then gives the pictures its next stage is drawn from (camera
rings, camera guides, reference views) and is **fine-tuned** on frames redrawn from them. Solve cameras is in pack `graft.control`
(`python/plugins/graft-control`), the rest in `graft.mesh3d` (`python/plugins/graft-3d`), category 3D > Splat.

## Files

Solve cameras reads a multi-view Depth Anything 3 checkpoint, the `model.safetensors` of DA3-LARGE-1.1 (1.64 GB, recommended),
DA3-BASE or DA3-SMALL (depth-anything on Hugging Face), placed in `annotators`. Graft offers DA3-LARGE-1.1 on the node when it is
missing (saved as `da3_large_1.1.safetensors`). The mono and metric checkpoints see one picture at a time and are refused with a
sentence that says so. The weights of DA3-BASE and DA3-SMALL are Apache-2.0, as is the code Graft follows
(ByteDance-Seed/Depth-Anything-3). For DA3-LARGE-1.1 the model card names Apache-2.0 and the authors' GitHub table CC BY-NC 4.0, so
commercial use is not settled. The giant and nested checkpoints are not Apache. Training needs no model file.

## Nodes

| Node | What it does | Defaults (H3-Splat's) |
|---|---|---|
| Solve cameras (Depth Anything 3) | one to six videos (each with its matte) to the cameras of every frame, the frames and mattes joined in order, seed points and a depth picture per solved frame | at most 170 frames (every n-th of each video), 504 px, the cameras from the rays (the camera head is the other choice), the reference view by `saddle_balanced`, seed points above the 55th percentile of the confidence, at most 150,000 |
| Train splat | frames, cameras and mattes to a splat, its refined cameras, a sheet of views from six sides at five heights and the PSNR of the held-out frames | 30,000 steps, SH degree 1, at most 450,000 Gaussians, silhouette weight 0.15, pose refinement on, antialiasing on, seed 0 |
| Fine-tune splat | a splat and new frames with their cameras to a splat | 30,000 steps, all frames, at most 650,000 Gaussians, silhouette weight 0.20, the centres at 0.35 of the first run's rate, pose refinement off |
| Render splat camera rings | the splat along its cameras, one ring per video (resampled to `ring_length` frames), and a close orbit of the head and upper body waving from -15 to +25 degrees, with the rings' cameras | 768 x 1152, 124 frames a ring |
| Render splat camera guides | guide videos 480 px high around the splat, high (45 degrees), overhead (65 up to 84 and back) and low (-42), in depth clay (near light, far dark, on grey) or colour, each with its first frame as a colour still 1152 px high, and their cameras | 124 frames, depth clay |
| Splat reference views | from the first video: the frames nearest front, right, back and left, the face of a clean picture cut where the front frame's head is, a 3 x 2 grid of head crops (front, front-right, right, back, left, front-left) and a body sheet, on grey 150 | head 0.34 of the matte's height |

Solve cameras pads every frame to a square with neutral grey 150 (H3-Splat's rule) and runs all the solved frames through the
network at once; the frames between them get cameras between their neighbours (slerp). Its depth and seed points come from the frame's
part of the square, inside the mattes eroded by 2 px. The world is that of the reference view, in the network's own scale.

Train splat starts from the seed points cleaned of outliers, at half the distance to their neighbours and opacity 0.5. Each step draws
one frame over a random background and fits 0.8 L1 + 0.2 (1 - SSIM) and the silhouette against the matte, with opacity, scale,
anisotropy and spherical-harmonics regularisation; the SH degree rises one band per 1,000 steps. From step 500 to 80% of the run MCMC
moves the Gaussians that faded onto live ones, adds 5% every 100 steps up to the cap, and nudges the faint ones with noise; from step
500 each frame's camera is refined. Every 12th frame (from frame 1) is held out, and its PSNR inside the matte over grey is reported.
At the end faint, huge and far Gaussians are pruned and the splat is turned upright: y down along the first video's camera up, the
first camera in front (-z), the spherical harmonics turned with it.

The rasteriser is Graft's pure PyTorch one ([Gaussian splats](../../../../docs/gaussian-splats.md)); no CUDA code is compiled. The frames are written
once to the job's folder and read one at a time, and a picture is composited and differentiated in bands of rows, so a run holds
the Gaussians, one band, and up to 1.2 GB of sorted (pixel, Gaussian) pairs, which are sorted once a step. A pixel's box per Gaussian is
cut to where its alpha reaches 1/255. Training takes longer than with gsplat's CUDA kernels: at 704 x 1280 on a 24 GB card a step takes
about 0.4 seconds with 123,000 Gaussians and 0.87 with 650,000. 6,000 steps give a coarse proxy (the guides' input), 30,000 the full run. On the CPU the same seed gives the
same splat; on a graphics card the gradient sums come in another order each run.

## Workflows

- Template **Splat training from an orbit video** (`assets/templates/splat-orbit-video-to-splat.graft`): Load video, BiRefNet mattes,
  Solve cameras, Train splat, Preview splat, Save splat (PLY), the check views and a 120-frame turn saved as a video.
- Template **Splat training camera guides and reference views** (`assets/templates/splat-camera-guides.graft`): a coarse proxy (6,000
  steps), the three guide videos in depth clay with their first frames, the face crop, head grid and body sheet.
- `python/plugins/graft-3d/examples/splat-polish-from-rings.graft`: the splat's camera rings matted again and the splat fine-tuned on
  them (in H3-Splat a video model redraws the rings sharper first).

The example video `examples/input/turntable.mp4` is a turntable of a toy figure of our own on a floor of random colours. Run through
the first template with 3,000 steps instead of 30,000, its splat showed the figure and its floor from every side, a little soft
(17.7 dB held out).

## Memory

On a 24 GB card the first template (72 frames at 512 x 768, 3,000 steps) held at most 14.6 GB on the card. Solve cameras on 72 frames
at 504 px (DA3-LARGE-1.1, bf16) is the largest step, 9.8 GB at its peak in the worker: every solved frame goes through the network at
once, so the peak grows with `max_frames`. Train splat at 512 x 768 with 450,000 Gaussians needed at most 4.8 GB in the proof's runs and
6.5 GB in the worker beside the two models it keeps loaded; the renders of the rings and guides less. The worker's memory stayed under
10.5 GB, and frames and mattes are read from disk one at a time. These training figures are from before the pairs were sorted once a
step; training needs less now (3.2 GB at 704 x 1280 with 650,000 Gaussians).

With PyTorch limited to 12 GB the whole chain ran (solve, 1,000 training steps, renders, fine-tune; solve 9.4 GB at its peak). Limited
to 8 GB, Solve cameras on 72 frames ran out of memory; with `max_frames` 36 it took 7.3 GB and the rest ran (training at most 1.8 GB in
that short run, and 4.6 GB at the full 450,000 Gaussians, measured without a limit).

## Proof

A turntable of a toy figure of our own (a mesh on a checkered disc with striped stones, rendered at 512 x 768, 72 frames, a 15 degree
look down) went through Solve cameras, Train splat (10,000 steps), the rings, guides and reference views and Fine-tune splat on its own
re-matted rings, and was looked at beside the source frames. With the ray pose the solved cameras were within 12.4 degrees of the
true ones (median 6.9) after alignment; the camera head mistook the back for the front in 8 of the 72 frames, which is why the rays
are the default. The splat reached 32.2 dB on the trained frames and 17.5 dB on the held-out ones (camera errors show there as
shifted pictures); the fine-tune on the rings, whose cameras are the splat's own, gave 22.2 dB held out. The figure is recognisable
and upright from every side, the face in front.

## Limits

- One subject, filmed or generated all around. Depth Anything 3 solves the cameras without features or bundle adjustment; on a
  plain background with repeated patterns its cameras can be off by several degrees, which training's pose refinement only partly
  mends, and the result can change with small changes of the frames: the proof's turntable on a checkered floor, encoded as an mp4,
  had a third of its cameras off by more than 20 degrees (none from the raw frames). The reference rule `first` solved it. Frames with a still background behind a turning subject (a turntable shot) are not an orbit: the background must turn with it.
- No CUDA kernels: a full run takes hours. Fewer steps or a lower cap shorten it.
- The cameras are pinhole cameras with the principal point in the middle, one focal length for all frames. Depth Anything 3
  overestimates it on a narrow view (1,860 px for a true 1,220 on the proof's turntable); the scene is solved in its own scale anyway.

## Checked against the releases

`python -m unittest test_splat_training` in `python/graft-worker/tests` holds the multi-view network equal to the Depth Anything 3
release (`oracle_da3.py`, generated from it) on tiny random weights: depth, confidence and cameras from 1, 2, 3 and 5 views with
every reference rule, the cameras from the rays, and one picture; also the position table and norms of the single-picture path. It holds
Graft's MCMC moves equal to gsplat 1.5.3's (`oracle_mcmc.py`) over 30 steps on a fixed seed, trains a tiny scene of our own to a set
PSNR, and checks the picture and gradients against the compositing rules written out pixel by pixel, the banded gradients, the SH rotation, the upright frame, cancelling and the render nodes.
`python -m graft_core_dev.check_family splat_training` runs the nodes as a chain on a tiny checkpoint laid out as the release's.
On the real DA3-LARGE-1.1 weights Graft and the release gave the same depth and cameras bit for bit.

