# Image to splat (Sharp)

Turn one photo into about 1.2 million 3D Gaussians in one pass of Apple Sharp: the photo is stretched to 1536 x 1536 as the release does, Sharp predicts a two-layer metric depth and two layers of Gaussians on a 768 x 768 grid, and they are placed in metres through the photo's own camera. The splat is in OpenCV axes (x right, y down, z forward) with the photo's camera at the origin looking along +z, so a camera can move from there by real distances (Render splat camera move; fov, width and height are the photo's camera for it). The camera comes from focal_mm (35 mm equivalent, as Load photo and focal length reads it from the photo) or, when above 0, fov. Views near the photo's look best: what the photo does not show is guessed.

## Inputs

- **model** (`Model<sharp>`)
- **image** (`Image`)
- **Focal length (mm)** (`Float`, default 30.0): 35 mm equivalent focal length of the photo's camera; 30 when unknown, as the release assumes.
- **FOV** (`Float`, default 0.0): Field of view across the photo's width, degrees; 0 = from the focal length.

## Outputs

- **splat** (`Opaque<graft.mesh3d.splat>`)
- **fov** (`Float`)
- **width** (`Int`)
- **height** (`Int`)
- **count** (`Int`)

Node type `graft.mesh3d@1.0/ImageToSplatSharp`, category `3d/splat`.
