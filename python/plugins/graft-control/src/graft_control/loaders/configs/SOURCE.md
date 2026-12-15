# Provenance of the vendored ControlNet configs

| File | Written from | Licence |
|---|---|---|
| `sdxl_controlnet.json` | the SDXL base UNet architecture (the core pack's vendored `configs/sdxl/unet/config.json`: block widths, attention heads, cross-attention and pooled-embedding sizes, the three-level down path a ControlNet copies) as a diffusers `ControlNetModel` config | CreativeML Open RAIL++-M for the architecture parameters (see the core pack's `configs/sdxl/LICENSE.md`); diffusers' parameter names, Apache-2.0 |
| `sdxl_union.json` | the same plus diffusers' `ControlNetUnionModel` constructor parameters (`num_control_type` 8 for the eight-type union releases, transformer fuser width 320, 8 heads, 1 layer) | as above; diffusers Apache-2.0 |

| `sd15_controlnet.json` | the SD 1.x UNet architecture (the core pack's `families/sd15/config.py`: block widths 320/640/1280/1280, 8 attention heads, cross-attention 768, four levels) as a diffusers `ControlNetModel` config with the 16/32/96/256 hint embedding every v1.x release uses | CreativeML Open RAIL-M for the architecture parameters; diffusers' parameter names, Apache-2.0 |

The configs describe architectures only; no weights are vendored. The loader prefers a sibling
`config.json` (read as JSON) and reads the parts that differ between releases (transformer depth per
block, hint-embedding widths, number of union control types) from the file's tensor shapes, so these
files are a fallback, never a guess that is used unchecked: a config whose shapes do not fit the file is
an error.
