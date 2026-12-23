# Render splat camera guides

Guide videos of a (coarse) splat for orbits a video model cannot find by itself: high (45 degrees), overhead (65 up to 84 and back) and low (-42, under a floorless subject), in depth clay (shape without colour, so unseen sides do not bleed) or colour, 480 px high, and each orbit's first frame as a colour still 1152 px high to anchor it.

## Inputs

- **splat** (`Opaque<graft.mesh3d.splat>`)
- **cameras** (`Opaque<graft.core.cameras>`): The splat's cameras (their first video sets the up, the front and the distance).
- **length** (`Int`, default 124): Frames per orbit.
- **mode** (`String`, default depth_clay)
- **high_elevation** (`Float`, default 45.0)
- **overhead_peak** (`Float`, default 84.0)
- **low_elevation** (`Float`, default -42.0): -42 under a floorless subject, -22 over a floor.
- **fps** (`Float`, default 24.0, advanced)

## Outputs

- **high_guide** (`Video`)
- **high_f0** (`Image`)
- **overhead_guide** (`Video`)
- **overhead_f0** (`Image`)
- **low_guide** (`Video`)
- **low_f0** (`Image`)
- **cameras** (`Opaque<graft.core.cameras>`)

Node type `graft.mesh3d@1.0/RenderSplatGuides`, category `3d/splat`.
