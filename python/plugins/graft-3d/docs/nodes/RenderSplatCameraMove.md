# Render splat camera move

Move a camera by real distances from where a photo was taken and film the Gaussians, as Apple Sharp's release renders its videos: rotate forward (side to side while moving in and out), rotate (a circle facing the scene), swipe (left to right) or shake (side to side, then up and down). The camera starts at the origin looking along +z (OpenCV axes, as Image to splat (Sharp) gives the splat) and keeps looking at a point at the scene's near depth (its 10th percentile, at least 2 m). How far it moves follows the nearest part of the scene: sideways disparity times the view's diagonal times that depth, forward zoom times that depth. Pictures, coverage mask and video; CPU or CUDA.

## Inputs

- **splat** (`Opaque<graft.mesh3d.splat>`)
- **move** (`String`, default rotate forward)
- **frames** (`Int`, default 60)
- **width** (`Int`, default 768)
- **height** (`Int`, default 512)
- **FOV** (`Float`, default 60.0): Across the width, degrees: the photo's own (Image to splat (Sharp) gives it) keeps the first frame as the photo.
- **disparity** (`Float`, default 0.08, advanced): Sideways reach, as the release's max_disparity.
- **zoom** (`Float`, default 0.15, advanced): Forward reach, as the release's max_zoom.
- **background** (`String`, default #000000)
- **fps** (`Float`, default 30.0, advanced)

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)
- **video** (`Video`)

Node type `graft.mesh3d@1.0/RenderSplatCameraMove`, category `3d/splat`.
