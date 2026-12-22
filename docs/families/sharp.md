# Apple Sharp (photo to 3D splat)

Apple's Sharp ("Sharp Monocular View Synthesis in Less Than a Second") turns one photo into about 1.2 million 3D Gaussians in one
pass of the network: a DINOv2-L/16 encoder reads the photo at 1536 x 1536 in overlapping patches, a depth decoder predicts two
layers of metric depth, and a Gaussian decoder places two layers of 768 x 768 Gaussians through the photo's own camera, in metres.
The result is a [Gaussian splat](../gaussian-splats.md): it opens in the splat viewer, renders with Render splat and saves as PLY
or SPZ. Pack `graft.mesh3d` (`python/plugins/graft-3d`), category 3D > Splat; the loader is in Loaders > 3D.

## Files

| Declared model | File (apple/Sharp) | Size | What |
|---|---|---|---|
| `apple-sharp` | `sharp_2572gikvuh.pt` | 2.8 GB | the whole network: encoder, depth decoder and Gaussian decoder |

Graft offers it on Load Apple Sharp when it is missing. The release is a PyTorch pickle, so Graft's model scan never opens it: a
`.pt` in a `mesh_models` folder whose name says Sharp (`sharp_2572gikvuh.pt`, or a copy renamed such as `apple-sharp.pt`) is
listed as Apple Sharp. Load Apple Sharp reads it only with PyTorch's weights-only reader, which builds tensors and runs no code; a
file that needs more than that, a training checkpoint, another model's file or a file with weights missing is refused with a
sentence that says which. The depth-alignment network and the two classification heads the file also holds are not used when
predicting and are skipped.

Licences: the weights are under Apple's Machine Learning Research Model License<sup>NC</sup>: research only, not for commercial use,
outputs included. The code Graft adapted from apple/ml-sharp is under Apple's sample code licence; see
[SOURCE.md](../../python/plugins/graft-3d/src/graft_3d/sharp/SOURCE.md).

## Nodes

| Node | What it does | Defaults (the release's) |
|---|---|---|
| Load Apple Sharp | the release's checkpoint to the network | fp32, as the release computes |
| Load photo and focal length | a photo and the focal length its camera wrote in it (EXIF), with the field of view | 35 mm equivalent, else the focal length (times 8.4 below 10 mm, a phone's), else 30 mm |
| Image to splat (Sharp) | a photo and its focal length (or field of view) to a splat in metres, with the field of view, width and height of the photo's camera | one photo at a time |
| Render splat camera move | films a splat from the photo's camera moving by real distances: rotate forward, rotate, swipe or shake | 60 frames at 30 fps, disparity 0.08, zoom 0.15 |

The photo is stretched to 1536 x 1536 as the release does, whatever its size or shape; the Gaussians are placed back through the
photo's own camera, so they line up with the photo. The splat is in OpenCV axes (x right, y down, z forward, up is -y), with the
photo's camera at the origin looking along +z, and the splat records them; the viewer opens it from the photo's viewpoint. The
camera comes from `focal_mm` as a 35 mm equivalent over the photo's diagonal, as the release reads it, or from `fov` across the
width when that is above 0. A photo whose EXIF has no focal length is read as 30 mm, as the release does; give the real value
when you know it, since depth and distances scale with it.

Render splat camera move follows the release's own videos: the camera looks at a point at the scene's near depth (its 10th
percentile, at least 2 m), moves sideways by disparity times the view's diagonal times the nearest depth, and forward by zoom times
that depth. With the photo's field of view, width and height, the first frame of rotate forward and of shake is the photo again.

Colours: Sharp predicts linear colours; the splat keeps sRGB colours as degree 0 spherical harmonics, as the release's PLY writer
does, so its files and Graft's match. There is no view-dependent colour.

## Workflows

- Template **Apple Sharp photo to 3D splat** (`assets/templates/sharp-image-to-splat.graft`): the photo and its focal length,
  Sharp, Preview splat, and an orbit around the photo's viewpoint (the release's rotate move) saved as a video.
- `python/plugins/graft-3d/examples/sharp-camera-move.graft`: the release's rotate forward move in metres, with the photo's own
  camera, saved as a video, and the splat saved as a PLY with its poster.

## Memory

On a 24 GB card the template's prediction used at most 6.9 GB (torch's peak; the weights are 2.6 GB of it), and the camera moves
less. The template also ran with torch limited to 12 GB and to 8 GB (`set_per_process_memory_fraction`) at the same peak, and the
Gaussians predicted under those limits were equal bit for bit to those without.

## Limits

- One photo. What the photo does not show (behind objects, outside the frame) is guessed and blurs or breaks up; views near the
  photo's look best, as the release's own videos stay near it.
- Distances in metres come from the network's depth estimate and the focal length: a wrong focal length scales the scene.
- The photo is read at 1536 x 1536 and the splat has 768 x 768 x 2 Gaussians whatever the photo's size, so a much larger photo
  gains no detail.
- No transparency: an alpha channel is dropped, as the release does.
- No watermark: the release adds none.

## Checked against the official code

`python -m unittest test_sharp` in `python/graft-worker/tests` compares the network with the release's own code
(`oracle_sharp.py`, the release's modules cut down, timm's ViT written out) on tiny random weights: the depth and Gaussian outputs,
the Gaussians in metres, the unprojection, and the camera moves. It also loads a checkpoint laid out as the release's with the
weights-only reader and checks the refusals. `python -m graft_core_dev.check_family sharp` runs the nodes on a tiny
checkpoint laid out as the release's, also with every block of the network streamed (`graft_core_dev.streamed sharp`). The mug of the project's teaser picture, run through the template, gave novel views
that match the release's published one (its handle and rim, the cork stack behind it).
