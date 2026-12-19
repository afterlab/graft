# Pixal3D (graft.mesh3d)

Pixel-aligned image-to-3D (TencentARC, SIGGRAPH 2026, MIT) on the TRELLIS.2 stages: the same cascade and latent spaces,
but every stage is conditioned on DINOv3 features back-projected onto the voxels through the prompt's camera, plus the
global DINOv3 tokens, so the result lines up with the input pixels. Single image and posed multi-view checkpoints.

## Files

| File | What | Download id |
|---|---|---|
| `pixal3d_bf16.safetensors` (11.0 GB) | every single-view stage in one file (Comfy-Org repackage) | `pixal3d-bf16` |
| `pixal3d_multiview_bf16.safetensors` (11.0 GB) | every multi-view stage | `pixal3d-multiview-bf16` |
| `dino_v3_L_naf_fp32.safetensors` (1.2 GB) | DINOv3 ViT-L/16 + the NAF upsampler (DINOv3 License; NAF Apache-2.0) | `pixal3d-dinov3-naf` |
| `ss_dec_conv3d_16l8_fp16.safetensors` | TRELLIS's sparse-structure decoder (shared with TRELLIS.2) | `trellis-ss-decoder` |

The release's own one-stage files (`TencentARC/Pixal3D` `ckpts/*`, float32, `_mv` for multi-view) load too. The int8
`convrot` repackages are not supported (scaled int8 weights).

## Nodes

- **Load Pixal3D model**: one stage (`ss_flow`, `shape_512`, `shape_1024`, `tex_1024`); pick the stage for the all-stages file.
- **Load Pixal3D encoder**: the DINOv3 + NAF file.
- **Pixal3D image prompt**: one object image and its mask, cropped square (1.1 x the object's box) on black, with the
  horizontal field of view of that crop (default 49.13 degrees, the release's; 20 in the template). Background removal is a separate node.
- **Pixal3D multi-view prompt**: posed views (main view first), azimuths and elevations in degrees on one orbit, field of
  view, distance (0 = the object fills the frame). Views are used as framed and premultiplied by their mask.
- **Pixal3D sparse structure**: 16^3 flow + TRELLIS decoder -> occupied cells at 32^3 (12 steps, CFG 7.5, rescale 0.7,
  interval 0.6-1, time warp 5).
- **Pixal3D shape latent**: shape flow on the cells (512 on 32^3; 1024 on the upsampled cells of the cascade) (12 steps,
  CFG 7.5, rescale 0.5, warp 3).
- **Pixal3D texture latent**: texture flow from the shape latent (12 steps, CFG 1, interval 0.6-0.9, warp 3).

The latents are `Opaque<graft.mesh3d.trellis2_latent>`: the TRELLIS.2 decoder nodes turn them into a mesh and PBR
voxels. Encoder settings per stage (advanced `image_size` / `upsample`, 0 = these): sparse structure 512 px without
NAF; shape 512 at 512 px, NAF 512; shape 1024 at 1024 px, NAF 512; texture 1024 px, NAF 1024.

## Limits

- No camera estimation (the release uses MoGe-2 when no field of view is given): set the field of view.
- The release's 1024 / 1536 cascade: 512 shape latent -> TRELLIS.2 upsample structure (shape decoder) -> 1024 shape latent
  -> texture latent -> TRELLIS.2 decode shape / decode texture. The texture flow is trained for the cascade's cells (64^3
  to 96^3); on the 512 cells its latent is only a check.
- Examples (in the plugin's `examples/` folder): `pixal3d-image-1024.graft`, `pixal3d-multiview-1024.graft` (the release's example views),
  both the 1024 cascade to a textured GLB.
- Checks: `python -m graft_core_dev.check_family pixal3d` (tiny weights, captured headers) and
  `python -m graft_3d.pixal3d.oracle <Pixal3D checkout> <NAF checkout>` (differential against the official code, CPU).
