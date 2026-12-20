# Graft utilities (`graft.utils`)

A built-in pack of small, dependable nodes. Everything runs on the CPU in the core pack's torch environment.

| Category | Nodes |
|---|---|
| `text/select` | Dynamic string, Random line from file, Round robin, Tag selector |
| `image/blend` (Blend and color) | Blend images, Color ramp, Levels, Split toning |
| `image/effects` | Blur, Chromatic aberration, Color filter, Edge enhance, Glare, Grain, Invert, Pixelate, Posterize, Sharpen, Vignette |
| `image/transform` | Flip, Rotate, Transform, Move image |
| `image/io` | Compress and save |
| `image/transform` (grids) | Image concat, Image grid, XY grid, Sweep values |

## Grids and sweeps

Image concat, Image grid and XY grid arrange a `List<Image>` in 8-bit RGB. XY grid draws a label above each column and beside each
row in the Inter font of `assets/fonts` (SIL OFL, licence beside the font; Pillow's built-in font when that folder is not found).
Sweep values turns two comma-separated lists into the per-cell lists a Map node needs, row by row, and the axis labels for XY grid.
The sweep recipes are subgraph nodes (`XYSeed`, `XYCfg`, `XYSteps`, `XYLora`, in `subgraphs/`): sweep values, then a Map over a
one-cell body (sampler and decode), then the labelled grid. Their body is typed for SDXL-family models; starter templates
`xy-seed`, `xy-cfg`, `xy-steps` and `xy-lora` show each one.

The original pack's Concatenate string, Load text, Color adjust, Crop and Scale are not repeated here: Graft's own String
concat, Load text, Adjust colors (with sharpness), Crop image and Scale image do the same, and search finds them by the
original names.

Images are `[B, H, W, 3]` floats in 0..1; every node processes the whole batch. Blend and the transform nodes work in float
(no 8-bit rounding); the colour, effect and save nodes work frame by frame in 8-bit RGB (Pillow and numpy). The transform
nodes take an optional `Mask` and apply the same geometry to it; the `mask` output is that mask, or the coverage of the
source image when none was given.

## Determinism and Round Robin

Graft runs are cached and deterministic, so random choices come from a `Seed` input (Dynamic string, Random line from file,
Grain): the same seed always gives the same result. Set the seed widget to `increment` for a new value on each run.

Round robin has no hidden counter. Its `position` input is a `Seed`; with the widget in `increment` mode (the default,
starting at 0) run `n` selects item `(n // images_per_item) mod item_count` and reports `count/images_per_item` and the
overall progress. `batch_count_needed` is `items x images_per_item`, the number of runs for one full pass; after the last
item it wraps to the first. `fixed` mode pins one position.

## Differences from the original pack

- Every node processes the whole batch (the original handled only the first image of a batch).
- Random choices use a `Seed` input; Grain gained a `seed` (the original used an unseeded generator). Round robin's hidden
  per-batch log file is replaced by the seed position above.
- Random line from file takes a `File` input (file picker) instead of a folder name or an arbitrary path
  string, so a shared graph cannot read paths the user did not pick; the 8 MiB limit applies and Latin-1 is the fallback encoding.
- Levels needs `white_point > black_point`.
- Compress and save writes through the run's output folder (same numbering and sub-folder rules as Save image), PNGs embed the
  graph, and for PNG the quality sets the compression level (the original also passed `optimize`, which forced level 9, so
  its quality never changed a PNG).
- Choices are lowercase ids (`multiply`, `black_and_white`); the transform nodes take and return an optional mask.
- Blend and the transform nodes keep float values; the other image nodes are 8-bit RGB inside each node (rounded to nearest,
  the original truncated); alpha is not carried (Graft images are RGB, masks are separate).

## Credits

Parts of this plugin are ported from [isekai-comfy-node](https://github.com/isekai-sh/isekai-comfy-node) by isekai-sh,
MIT licensed (Copyright (c) 2025 isekai-sh). The licence text is in [NOTICE](NOTICE). The language-model and publishing nodes
of that project are not included.
