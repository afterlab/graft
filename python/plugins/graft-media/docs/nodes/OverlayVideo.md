# Overlay video

Lay a video or an image over a base video at a pixel position (from the top-left), optionally scaled, with an opacity, a blend mode and an optional mask (1 = opaque). start_frame sets the base frame it appears on; a still overlay stays on to the end, a video overlay plays once (or loops). The base audio is kept. Give the overlay as a video or as an image. For single pictures, use Paste image.

## Inputs

- **base** (`Video`)
- **overlay** (`Video`, optional)
- **overlay_image** (`Image`, optional): Used when no overlay video is connected.
- **mask** (`Mask`, optional): Alpha of the overlay, 1 = opaque (one mask frame per overlay frame, or one for all).
- **x** (`Int`, default 0): Pixels from the left edge (below 0: partly outside).
- **y** (`Int`, default 0): Pixels from the top edge (below 0: partly outside).
- **scale** (`Float`, default 1.0)
- **opacity** (`Float`, default 1.0): 0 (invisible) to 1 (opaque).
- **blend** (`String`, default normal)
- **start_frame** (`Int`, default 0): Frame of the base video at which the overlay begins.
- **loop** (`Bool`, default false): Repeat a video overlay until the end of the base.

## Outputs

- **video** (`Video`)

Node type `graft.media@1.0/OverlayVideo`, category `video`.
