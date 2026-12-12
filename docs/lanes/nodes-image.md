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
