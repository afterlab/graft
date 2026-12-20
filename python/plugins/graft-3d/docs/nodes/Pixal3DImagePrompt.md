# Pixal3D image prompt

One object image as the Pixal3D prompt: cropped square around the object (1.1 x its box), composited on black, with the camera Pixal3D projects through. The field of view is that of the cropped square, not of the whole photo, and it is not estimated: 20 degrees is a good start, and the template uses it. Remove the background first (a background-removal node gives the mask).

## Inputs

- **image** (`Image`)
- **mask** (`Mask`, optional): The object's alpha, or its inverse (see mask_is).
- **mask_is** (`String`, default object): object: 1 = object, as a background-removal node or Load image (a PNG's transparency) gives it. background: 1 = background.
- **Field of view** (`Float`, default 49.13): Horizontal field of view in degrees of the square around the object, which is narrower than the photo's. Product pictures and shots from a distance: 10 to 20. A phone photo: about 40 when the object fills half of its width, 25 when it fills a third. Too wide a value bends the object and can leave loose parts beside it.
- **mesh_scale** (`Float`, default 1.0, advanced): Object scale in the unit cube (the release uses 1).

## Outputs

- **prompt** (`Opaque<graft.mesh3d.pixal3d_prompt>`)
- **image** (`Image`)

Node type `graft.mesh3d@1.0/Pixal3DImagePrompt`, category `3d/pixal3d`.
