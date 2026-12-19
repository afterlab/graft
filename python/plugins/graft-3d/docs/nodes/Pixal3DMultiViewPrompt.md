# Pixal3D multi-view prompt

Several posed views of one object as the Pixal3D prompt, for the multi-view checkpoints. The first view is the main (front) one; each view sits on an orbit around the object at its azimuth (degrees about the up axis; 90 = seen from the object's right) and elevation, all with the same field of view and distance. The views are used as framed (square images, the object centred), premultiplied by their mask.

## Inputs

- **images** (`Image`): The views, main view first (each input one image or a batch). A list, at least 1: the "Add" row under the last one adds another (a click, a wire dropped on it, or Alt+A with the node selected); the x on a row takes it out and the ones below move up.
- **masks** (`Mask`): The objects' alphas, one per view in the same order, or their inverses (see mask_is); none = the views are used whole. A list, at least 0: the "Add" row under the last one adds another (a click, a wire dropped on it, or Alt+A with the node selected); the x on a row takes it out and the ones below move up.
- **mask_is** (`String`, default object)
- **azimuths** (`String`, default 0, 90, 180, 270): One azimuth per view in degrees, comma-separated.
- **elevations** (`String`, default ""): One elevation per view in degrees (empty = all 0).
- **Field of view** (`Float`, default 20.0): Horizontal field of view in degrees.
- **distance** (`Float`, default 0.0): Camera distance from the object's centre (unit cube); 0 = the distance at which the object fills the frame.
- **mesh_scale** (`Float`, default 1.0, advanced)

## Outputs

- **prompt** (`Opaque<graft.mesh3d.pixal3d_prompt>`)

Node type `graft.mesh3d@1.0/Pixal3DMultiViewPrompt`, category `3d/pixal3d`.
