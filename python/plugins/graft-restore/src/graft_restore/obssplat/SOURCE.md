# ObsSplat sources

Adapted (not copied as a package) from latrixlabs/obs-splat @ 63843868425b4ec8dbca9ef462ee71720d0df548 (Apache-2.0; the licence text is
`LICENSE-obssplat` at the pack root). The port follows the release's pure-PyTorch backend (`OBSSPLAT_BACKEND=pytorch`): SDPA window
attention, the reference splat, ATen grid sampling. The tensor names are the release's, so `obssplat.safetensors` loads as it is.

- `raft.py`: `obssplat/models/flow/raft.py` (torchvision's RAFT-large, random-initialised and filled from the file; each frame encoded
  once, both directions refined together; the correlation lookup in FP32, the rest in bf16 on a GPU as the release does).
- `rvrt.py`: `obssplat/models/encoders/rvrt/` (model.py, layers.py, deform_attn.py): RVRT-128 with guided deformable attention, the
  window attention per window class with `scaled_dot_product_attention`. Beyond the release: the deformable attention streams over its
  taps with an online softmax for large inputs (no gradient), with the same values as the full form.
- `iart.py`: `obssplat/models/encoders/iart_align.py` (implicit alignment); in row strips for large inputs, the same values.
- `trajectory.py`: `obssplat/models/motion/` (bspline.py, trajectory.py, trajectory_head.py), `obssplat/models/visibility.py`,
  `obssplat/models/flow/consistency.py` and `obssplat/models/payload.py`: B-spline trajectories, visibility and the payload head.
- `splat.py`: `obssplat/models/splat/reference.py`: the FP32 splat by scatter (bilinear taps, the Gaussian blur, log coverage).
- `fusion.py`: `obssplat/models/fusion.py` (set fusion of the sources). `decoder.py`: `obssplat/models/decoders/s2d.py` (the FiLM
  S2D decoder with the tau and exposure conditioning). `scale_head.py`: `obssplat/models/decoders/scale_head.py` (x6, x8), in row
  strips for large outputs, the same values.
- `network.py`: `obssplat/models/obssplat.py`, `clip_model.py` and `config.py`: encode, render, the 20-frame windows with a halo of 2,
  the render batch from a byte budget. `runtime.py`: `obssplat/utils/precision.py` (strict FP32, here scoped to the node's call and
  restored after it instead of set for the whole process), `obssplat/runtime/tiled.py` (tiles with overlap and context, the region of
  interest, the tile from the free card memory with the release's figure for its pure-PyTorch path; the stitch buffer is counted before the
  tile is sized) and `obssplat/runtime/streaming.py` (scene cuts on 64 px luma thumbnails, the frames held across a cut; the thumbnails are
  area-resized with PyTorch where the release uses OpenCV's INTER_AREA).
- `lora.py`: `obssplat/lora.py`: `obssplat_lora` v1 adapters merged into the FP32 weights (linear and convolution layers); an adapter
  made for another configuration is refused.
- `loaders.py`, `nodes.py`: Graft's own (the file checks, the configuration from the metadata checked against the tensors, the nodes).
- Not ported: the Triton, Gluon and TMA kernels, CUDA graphs, the CPU C++ extension, the frame-pair fusion variant, fine-tuning and
  training, the command line, the video reader and writer, the UI and the evaluation tools.
- Weights: LatrixLabs/obs-splat @ 42b60889b4fcce9ecf310da9869c02491170eeb8 (Apache-2.0, not gated): `obssplat.safetensors` (fp32).
- `tests/data/obssplat_release_tiny.json` holds summaries of the release's own outputs on tiny random weights, written by
  `tests/obssplat_make_fixture.py` from the release's code at the revision above, its pure-PyTorch path on the CPU.
- `examples/input/gopro-plate.mp4` is the release's `examples/videos/gopro_plate.mp4` (GoPro dataset, CC BY 4.0; see `gopro-plate.txt`).
