# Splat fixture

`scene.ply`: 120 Gaussians of SH degree 3 in a unit ball (a fixed seed), written by the Python pack (`graft_3d.splat.ply`).
`scene.json`: three cameras (the viewer's orbit parameters, the world-to-camera matrix in OpenCV axes, intrinsics, background) and
`scene-N.png`: what the Python rasteriser (`graft_3d.splat.rasterize`) draws from each.

The Rust viewer's tests read the PLY and write it again byte for byte, build the same orbit cameras, and draw the same pictures within a
stated tolerance; the Python tests draw the PNGs again. Made by `python/plugins/graft-3d/dev/graft_3d_dev/splat_fixture.py`; run it
again only when the rasteriser's rules change.
