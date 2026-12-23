# Gaussian splats

A Gaussian splat is a 3D scene made of many small, soft, coloured blobs (3D Gaussians), each with a position, a size along its own three
axes, a rotation, an opacity and a colour that can change with the direction it is seen from (spherical harmonics). Graft reads, shows,
renders and writes them: models that make splats ([Apple Sharp](families/sharp.md), [Apple FLiTo](families/flito.md), the H3 Image to Splat workflow) end in a splat,
[Train splat](families/splat-training.md) fits one to the frames of an orbit video, and splats from other tools open in the same viewer.

## Files

| Format | What it is | Axes |
| --- | --- | --- |
| `.ply` | the standard 3DGS binary PLY (the layout of the 3DGS release: `x y z`, `f_dc_*`, `f_rest_*`, `opacity`, `scale_*`, `rot_*`, little endian) that splat viewers and editors read | OpenCV (x right, y down, z forward), unless Graft's comment in the file says otherwise |
| `.spz` | Niantic's compressed format, about a tenth of a PLY's size; versions 1 to 3 are read, version 3 is written | OpenGL (x right, y up, z back) |

Graft adds one comment line to the PLY files it writes (`comment graft axes=opencv up=0,-1,0 antialiased=0`); other programs skip it.
A PLY Graft wrote and read again gives the same numbers bit for bit. SPZ stores positions to about a quarter of a millimetre (for a scene
in metres), sizes, colours, opacities and rotations to 8 or 9 bits and the view-dependent colour to 4 or 5 bits, so a round trip is
equal within that; it keeps no up vector, so an SPZ always opens with +Y up.

Not read, each with a sentence that says so: a PLY that is a mesh or a point cloud, an ASCII or big-endian PLY, SuperSplat's compressed
PLY (save it from there as an ordinary PLY or as SPZ), a damaged or cut-short file.

## The viewer

A splat output (or a `.ply` or `.spz` file dropped on the window or opened in the Outputs panel) opens in the splat viewer:

- drag to orbit, right-drag or Shift+drag to pan, scroll to zoom, double-click or the reset button for the start view (from the front,
  where a photo's camera was);
- **Up** chooses the axis the scene turns about: +Y, −Y, +Z or −Z (it starts at the file's own up);
- the row shows how many Gaussians there are, their SH degree and the file size;
- **PLY** and **SPZ** save the splat in either format;
- a node shows a still picture of it.

It draws on the CPU. While you drag it draws a smaller picture, and from a splat of more than a million Gaussians every n-th of them
(the row says "1 in n while moving"); when you let go the whole picture follows.

## Nodes

| Node | What it does |
| --- | --- |
| [Load splat](../python/plugins/graft-3d/docs/nodes/LoadSplat.md) | a `.ply` or `.spz` file to a splat |
| [Save splat](../python/plugins/graft-3d/docs/nodes/SaveSplat.md) | a splat to `<prefix>_NNNNN.ply` or `.spz` in the output folder, with a PNG poster beside it |
| [Preview splat](../python/plugins/graft-3d/docs/nodes/PreviewSplat.md) | shows a splat in the viewer without saving it |
| [Render splat](../python/plugins/graft-3d/docs/nodes/RenderSplat.md) | pictures, the coverage mask and an orbit video from cameras around the splat (yaw, pitch, turn, field of view, zoom, size, background), on the CPU or the graphics card |
| [Render splat camera move](../python/plugins/graft-3d/docs/nodes/RenderSplatCameraMove.md) | pictures, mask and video from a photo's camera moving by real distances (Apple Sharp's rotate forward, rotate, swipe and shake), for a splat in metres made from that photo |
| [Solve cameras (Depth Anything 3)](../python/plugins/graft-control/docs/nodes/SolveCamerasDA3.md) | the cameras, depth and seed points of the frames of one or more videos of one subject, in one frame of reference |
| [Train splat](../python/plugins/graft-3d/docs/nodes/TrainSplat.md) | Gaussians fitted to frames with their cameras (MCMC 3DGS), with a held-out PSNR; [splat training](families/splat-training.md) |
| [Fine-tune splat](../python/plugins/graft-3d/docs/nodes/FinetuneSplat.md) | a splat trained on more on new frames with their cameras |
| [Render splat camera rings](../python/plugins/graft-3d/docs/nodes/RenderSplatRings.md) | the splat along its cameras, a ring per video, and a close orbit of the head, with their cameras |
| [Render splat camera guides](../python/plugins/graft-3d/docs/nodes/RenderSplatGuides.md) | depth-clay or colour guide videos high, overhead and low around the splat, and their first frames |
| [Splat reference views](../python/plugins/graft-3d/docs/nodes/SplatReferenceViews.md) | front, right, back and left frames, a face crop, a head grid and a body sheet |

Render splat draws with a pure PyTorch rasteriser, by the same rules as the viewer (a test holds the two equal on a small scene). To
make an orbit clip, give it `frames` (say 120) and connect its `video` output to Save video.
