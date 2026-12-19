# Pixal3D image prompt

One object image as the Pixal3D prompt: cropped square around the object (1.1 x its box), composited on black, with the camera Pixal3D projects through. The field of view is the photo's horizontal one; the release's default 49.13 degrees suits most product shots, a narrow one (about 11 degrees) removes perspective distortion of telephoto shots. Remove the background first (a background-removal node gives the mask).

## Inputs

- **image** (`Image`)
- **mask** (`Mask`, optional): The object's alpha, or its inverse (see mask_is).
- **mask_is** (`String`, default object): object: 1 = object (background-removal output). background: 1 = background, as Load image's mask from a PNG's transparency.
- **Field of view** (`Float`, default 49.13): Horizontal field of view of the photo in degrees.
- **mesh_scale** (`Float`, default 1.0, advanced): Object scale in the unit cube (the release uses 1).

## Outputs

- **prompt** (`Opaque<graft.mesh3d.pixal3d_prompt>`)
- **image** (`Image`)

Node type `graft.mesh3d@1.0/Pixal3DImagePrompt`, category `3d/pixal3d`.
