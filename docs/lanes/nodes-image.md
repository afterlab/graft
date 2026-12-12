# Lane nodes-image — notes

Owned by the nodes-image lane (see [PLAN.md](../PLAN.md) §3 and the coordinator split): the image, tiled and mask
modules of `leaxer-core`, `leaxer-detect`, `examples/` and the matching node-catalog sections. Each package agent
appends one section: what was built, evidence under `$LEAXER_EVIDENCE_DIR/<package>/`, deviations, inbox requests
handled, open items.

## N7 — Image, upscale, tiled upscale (2026-12-12)

**Built** (all under `python/plugins/leaxer-core/src/leaxer_core/`; the manifest is regenerated and parses with the Rust
types, `cargo xtask check-manifest`; `python -m leaxer check` is clean):

- `image/`: `load` (LoadImage: EXIF, animations as batches, painted mask / alpha / empty mask, decompression-bomb
  guard), `save` (SaveImage png/webp/jpeg, PreviewImage; PNG gets the sink's manifest and graph as compressed iTXt
  chunks `leaxer.manifest` and `leaxer.graph`; prefixes are reduced to plain path segments, files are created
  exclusively and numbered after the highest existing one), `scale` (ImageScale: Lanczos through Pillow in float per
  plane, bicubic/bilinear/area/nearest through torch; to_size with a zero side keeps the aspect, crop center), `crop`,
  `composite` (nine blends, opacity, mask at the source's size, out-of-bounds placement), `lut` (.cube 3-D and 1-D,
  domain keywords, trilinear through `grid_sample`, strength, size caps), `curve` + `color` (ColorAdjust; every
  stage is skipped at its neutral value so defaults are bit-exact; monotone cubic curves, master and per channel),
  `batch` (ImageBatch, BatchToList, ListToBatch for Image, Mask, Latent), `upscale` (LoadUpscaleModel,
  UpscaleWithModel), `nodes` (one import for the manifest's `modules`), `tensors`, and dev tooling `gate` +
  `gate_host`.
- `tiled/`: `grid` (tile grid and the passes of each seam mode), `blend` (feathered paste, reflect padding),
  `vae` (`TileCodec`), `run` (the pipeline, progress counted over every tile and pass), `nodes` (TiledUpscale),
  `gate`.
- `pyproject.toml`: `[tool.leaxer].modules` gained `leaxer_core.image.nodes` and `leaxer_core.tiled.nodes`.
- `docs/contracts/node-catalog.md`: LoadImage, SaveImage, LoadUpscaleModel, BatchToList/ListToBatch and TiledUpscale
  rows updated, and the as-built behaviour added to §4.7.

**Evidence** (`$LEAXER_EVIDENCE_DIR/N7/`; every image was opened and looked at):

- `image-gate.log` — the whole image gate through the worker's own executor: every method, blend, LUT, colour and
  curve case with its check, malformed-input refusals, the PNG chunk dump, path-safety cases.
- `scale-methods.png` — five methods to 256 px and a Lanczos center-crop to 640x360. `crop.png` — a 400x300 crop,
  equal to the tensor slice.
- `composite-blends.png` — all nine blends with a round mask at opacity 0.85.
- `lut-before-after.png` — original and four .cube LUTs from the local folder plus strength 0.5; the log adds
  synthetic LUTs (identity, red/blue swap, a 1-D inversion, a domain stretch) matching their expected result to
  1.8e-7 or better.
- `color-adjust.png` — original plus twelve settings (exposure, brightness, contrast, saturation, gamma, hue,
  temperature, tint, S curve, per-channel curve); defaults return the input bit for bit.
- `upscale-model.png`, log section "UpscaleWithModel" — a 2x ESRGAN-family model, whole image against tiles
  (overlap 32 / 16 / 0): mean difference to the whole-image result 0.0025 / 0.0042 / 0.0052, the zero-overlap tile
  crop shows its seam. The "out-of-memory fallback" section limits the process to 0.45 GB: the whole-image run
  fails twice, halves to 512 then 256 px tiles and finishes.
- `image-gate.log` "SaveImage": `saved/leaxer/out_00001.png` holds IHDR, two compressed iTXt chunks
  (`leaxer.manifest` 154 B stored / 278 B inflated, `leaxer.graph` 1860 / 9115 B, both valid JSON and equal to what
  the sink supplied), IDAT, IEND; pixels equal the input to 8 bit; numbering continues across runs.
  `load-masks.png` — mask from image alpha and from a painted file.
- `tiled-gate.log` and the `tiled-*.png` renders (2048x2048 from a 1024x1024 SDXL image, 2x2 tiles of 1024, 20
  steps, one SDXL checkpoint, seed fixed): `seam-crops-hard.png` — with no padding and no feather, `seam_fix none`
  shows four visibly different quadrants (seam jump 6.69, 1.0 = invisible), `band` leaves rectangle edges (1.44),
  `half_tile` (1.77) and `half_tile_intersections` (1.08) remove them. `seam-crops-default.png` — default
  feather (padding 64, blur 16): no visible seam without a fix (1.12); `half_tile` 1.12, `intersections` 1.08,
  `band` 1.25 (the strip re-render at denoise 0.4 redraws a hair tip, so band is the least safe mode).
  `seam-crops-hard-diff.png` — none against the fixed render and their difference. `tiled-detail.png` — Lanczos
  only, tiled, and upscale model + tiled. Progress equals tiles x steps (80 for four tiles, 160 / 160 / 180 for band /
  half_tile / intersections); the same settings twice give identical pixels; peak VRAM 9.0-9.6 GiB with the UNet resident.

**Deviations and findings**

- `SaveImage` has an extra advanced `quality: Int` port (webp/jpeg); webp and jpeg carry no embedded workflow.
- `BatchToList` / `ListToBatch` port names are `batch` / `items`; `T` is bounded to Image, Mask, `Latent<sdxl>` and
  `Latent<flux1>`. `TiledUpscale.negative` is optional like the Sampler's.
- Mask polarity is defined by LoadImage: painted file = painted/white selected; image alpha = transparent selected.
- `TiledUpscale` needs the `Vae<A>` handle's manager module to be a diffusers `AutoencoderKL` (`tiled/vae.py`,
  request sent to the nodes lane). It was run against a gate-built handle, not a loader node (N4 had not landed).
  Latents are encoded with the distribution mean.
- The gate hit two worker issues, both reported in the workers inbox: the executor's peak-memory reset fails as the
  first CUDA call of a process, and the manifest hash depends on node module import order (the gate imports node
  modules only after the host loaded the plugin).
- ColorAdjust defaults are mine (the catalog fixes only the names): additive controls neutral at 0, multiplicative at 1.

**Inbox handled**: `$LEAXER_INBOX/nodes-image.md` was empty. Requests written: workers (two items), nodes (three items).

**Open items**

- Re-run TiledUpscale through real loader and VAE nodes when N4 has landed (N8 or the first-light run); the handle
  contract above is the only coupling.
- `seam_fix: band` can redraw content inside the strip; keep `half_tile` as the recommended mode in the UI copy.
- LoadImage output (ImageValue) is CPU float32; very large batches are not streamed.


## N8 — Detection and detailing (2026-12-12)

**Built**

- `leaxer-core/src/leaxer_core/mask/`: `grow.py` (MaskGrow, MaskFeather), `crop.py` (the `leaxer.core.crop` opaque `CropRegion`,
  CropToMask, StitchCrops), `nodes.py` (one import; `leaxer_core.mask.nodes` added to the pack's `modules`). Manifest
  regenerated (33 nodes).
- `python/plugins/leaxer-detect/` (modules `["leaxer_detect.nodes"]`, manifest regenerated, 3 nodes, `python -m leaxer check`
  and `cargo xtask check-manifest` clean): `detections.py` (the `leaxer.detect.detections` opaque: boxes, scores, class ids and
  names, optional uint8 instance masks; bundle = named tensors + JSON), `safe_load.py` (weights-only, then a restricted
  unpickler, then an approval-gated full load), `yolo.py` (letterbox, forward, NMS, masks from the network we loaded; no
  `YOLO(path)`), `sam_model.py` (variant from the encoder width, box + centre-point prompts), `nodes.py` (Detect, SamSegment,
  SplitDetections), `subgraphs/face_detailer.leaxer.json` (checked with `cargo xtask check-graph`: 10 nodes, 12 links, 18
  interface inputs).
- Dev tooling (not imported by nodes): `gate.py`, `gate_more.py`, `gate_graph.py` (runs the subgraph file node by node through
  one worker executor per plugin, with implicit list mapping), `gate_view.py`, `gate_paths.py`. Run
  `python -m leaxer_detect.gate --checkpoint <sdxl file> --detectors <ultralytics folder> --sam <file> --out <dir>` under the GPU lock.

**Evidence** (`$LEAXER_EVIDENCE_DIR/N8/`, one SDXL render with three faces, 1216x832, seed fixed; `gate.log` is the whole run)

- `source.png` — the multi-face input. `detect.png` — a face box detector at thresholds 0.5 / 0.9 / 0.05 (three faces each, scores
  0.92 / 0.90 / 0.90) and the person segmentation model (three person masks); `gate.log`: `max_detections=2` keeps the two best,
  `labels="face"` keeps three, `labels="cat"` and a batch of two images are refused with a readable message.
- `sam.png` — filled boxes against SAM masks (about 30-38k px per face against about 95-106k for the box); the log shows the
  effect of `mask_threshold` (-2 / 0 / 2: union area 124k / 104k / 87k) and the passthrough without a SAM file.
- `split.png` and the log — SplitDetections orders (centre x 318 / 625 / 944 left to right; area; confidence), `limit`, empty list.
- `masks-grow-feather.png` — original, grow 16 tapered and square, shrink 12, feather 16, grow + feather; a full mask stays full at
  the border. `crops.png` — the three 512 px crops and their masks; `stitch-feather.png` — blue-tinted crops pasted back at feather
  0 / 16 / 48 (the seam disappears with feather); unmodified crops stitched back differ from the source by mean 0.0004 and are
  exact outside every region; empty lists leave the base alone; an empty mask is refused.
- `gate.log` "opaque bundles" — Detections and the crop region round-trip through `leaxer.opaque_registry` (uint8 masks, int64
  classes, JSON metadata). "loading safety" — a file with a layer class outside the allowlist and a pickle that calls `print` are both
  refused without approval (no code ran); with the file name in `ctx.approved_models` the first loads (logged with a warning), the
  second stays refused.
- `detailer.png`, `detailer-after.png`, `detailer-faces.png` — the FaceDetailer file run node by node (detect, SAM, split, grow, crop,
  encode, noise mask, sampler at denoise 0.45, decode, stitch; the face-list steps run once per face): before and after, the face
  mask output, a x8 difference image (changes sit on the faces, none elsewhere), and per-face before/after crops at 384 px.
  About 9.7 s for three faces on the GPU after the models were loaded.

**Deviations and findings**

- SAM with a box alone gave patchy masks on a face-plus-hair box (the single mask scored about 0.6); a positive point at the box centre
  as well gives clean masks (scores 0.94-0.97), so that is the prompt. The catalog's ports are unchanged.
- Ultralytics detector files do not load with `weights_only=True`. The restricted unpickler (explicit allowlist, see node-catalog §4.2)
  reads all four detector files on this machine; the one older file also needs `getattr(Detect, "forward")`, accepted for ultralytics
  classes only. The approval path needs `ctx.approved_models`, which the worker does not provide yet: until then a file outside the
  allowlist is refused (the safe default). Requests sent to the workers and core inboxes.
- Detect and SamSegment take one image (a batch is refused with the hint to map over a list); `max_detections` default 20.
- The FaceDetailer file uses the interface `bind` form with `Model<A>`, `Conditioning<A>`, `Vae<A>` port types; `sam` and `negative`
  have no constant (optional inner ports). Whether the compiler inlines a plugin graph exactly this way is for the core lane; the file
  parses with the Rust types and runs through the gate's own interpreter.
- MaskGrow's tapered mode is an octagonal footprint (alternating plus and square steps), not a true disc; the square mode is exact.
- The Rust compile/inline path for plugin subgraph nodes and the worker environment build were not exercised here (no GUI, no engine run);
  the gate runs the Python nodes through the worker's executor in process.

**Inbox handled**: `$LEAXER_INBOX/nodes-image.md` held one note from N4 (the Vae handle and `loading.vae.encode/decode` helpers): informational, marked DONE.
Requests written: workers (`ctx.approved_models`), core (the approval wiring and the plugin-subgraph interface form).

**Open items**

- TiledUpscale has still not been re-run through real LoadCheckpoint / VAE nodes (N4 landed; do it in first-light or X1).
- `ctx.approved_models` must be filled by the host from `load_unsafe_model` approvals before an off-allowlist detector can load.
- SAM is the only user of `point_coords`; an app option for other prompt modes is not in the catalog.

## N9: example graphs (2026-12-12)

**Built** (`examples/`): merged lane/nodes (N5, N6); the one conflict was the pack's `modules` list (union of both sides, plus `leaxer_core.mask.nodes`) and
the core manifest, regenerated from the merged code (38 nodes; the detect manifest is unchanged by the merge).
- Both contract examples copied in (`sdxl-vpred-full`, `flux-dev-gguf-sdxl-detail`), plus `sdxl-vpred-basic`, `retry-single-face` (Retry body: Sampler, VAEDecode,
  Detect, SplitDetections, ListLength, Compare eq 1 -> accept), `flux-schnell-fp8-offload` (fp8, `sequential_offload`, T5 fp8 on `cpu`, 4 steps),
  `flux-dev-gguf-q4ks`, `flux-inpaint` (MaskGrow, MaskFeather, VAEEncode, SetLatentNoiseMask, Sampler, VAEDecode, ImageComposite over the original).
  Every file has an interface (recipe inputs bound to real ports) and a layout. `examples/README.md` lists them.
- `examples/check_ports.py` (stdlib): checks every node type, input name, constant (type, choices, range, model kind), required port, link type
  (type variables unified per node, arch variables bound from model files and `EmptyLatent.arch`), interface bind and output, subgraph bodies, Retry ports
  derived from the body, FaceDetailer ports from its subgraph file, and the `requires` list, against the generated manifests.

**Evidence** (`$LEAXER_EVIDENCE_DIR/N9/`)
- `check-graph.txt`: `cargo xtask check-graph` for all 7 files (all parse). `check-ports.txt`: the port/manifest printout, 7 files ok. A deliberately broken copy (bad port name,
  bad choice, Int into Image, flux latent into an sdxl Retry) was reported with 4 problems, so the checker does catch them.

**Deviations and findings**
- The Rust `leaxer.std` / `leaxer.flow` manifests are still `todo!()`, so those ports are checked against docs/contracts/std-nodes.md and graph-format.md section 4, not a generated manifest.
- No example was executed (no models, per the row; the nodes were exercised by N4-N8 gates). The Retry body wiring and FaceDetailer inlining have not been through the Rust compiler (also a stub).
- Retry port shape (`max_attempts`, `seed`, body inputs, body outputs minus `accept`, plus `attempts`) follows graph-format section 4; adjust if the core lane's spec differs.

**Inbox handled**: N5 request done (`tiled_run` runs the model through `loras.engine.use_model`; manifest code hash regenerated, import checked, not run on a GPU); the control request (tile/crop regions to the sampler) is blocked until `sample(region=)` exists on lane/nodes and stays open.

**Open items**: run the examples end to end once models and the compiler exist (first-light / X1).

