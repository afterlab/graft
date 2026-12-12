# Graft utilities (`graft.utils`)

A built-in pack of small, dependable nodes. Everything runs on the CPU in the core pack's torch environment.

| Category | Nodes |
|---|---|
| `text/combine` | Concatenate string |
| `text/select` | Dynamic string, Random line from file, Round robin, Tag selector |
| `text/io` | Load text |
| `image/blend` (Blend and color) | Blend images, Color adjust, Color ramp, Levels, Split toning |
| `image/effects` | Blur, Chromatic aberration, Color filter, Edge enhance, Glare, Grain, Invert, Pixelate, Posterize, Sharpen, Vignette |
| `image/transform` | Crop, Flip, Rotate, Scale, Transform, Translate |
| `image/io` | Compress and save |

Images are `[B, H, W, 3]` floats in 0..1; every node processes the whole batch frame by frame in 8-bit RGB (Pillow and
numpy). The transform nodes take an optional `Mask` and apply the same geometry to it; the `mask` output is that mask, or the
coverage of the source image when none was given.

## Determinism and Round Robin

Graft runs are cached and deterministic, so random choices come from a `Seed` input (Dynamic string, Random line from file,
Grain): the same seed always gives the same result. Set the seed widget to `increment` for a new value on each run.

Round robin has no hidden counter. Its `position` input is a `Seed`; with the widget in `increment` mode (the default,
starting at 0) run `n` selects item `(n // images_per_item) mod item_count` and reports `count/images_per_item` and the
overall progress. `batch_count_needed` is `items x images_per_item`, the number of runs for one full pass; after the last
item it wraps to the first. `fixed` mode pins one position.

## Credits

Parts of this plugin are ported from [isekai-comfy-node](https://github.com/isekai-sh/isekai-comfy-node) by isekai-sh,
MIT licensed (Copyright (c) 2025 isekai-sh). The licence text is in [NOTICE](NOTICE). The language-model and publishing nodes
of that project are not included.
