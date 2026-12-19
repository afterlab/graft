# Parallax (video)

Turns a still and its depth map into a camera move (dolly, truck, pedestal or orbit) with real parallax: near things shift more than far ones. The background that a move uncovers is continued from what is around it. A move larger than the picture and its depth support is made smaller, and the log says so. The camera path comes out as JSON. Gives a Video.

## Inputs

- **image** (`Image`): One image, rendered over several frames, or a batch with one frame each.
- **depth** (`Image`): Depth map of the still, near = white (Depth map (Depth Anything 3) with its defaults). One map per image, or one for all; a map of another size is resized.
- **move** (`String`, default dolly in): The camera move.
- **amount** (`Float`, default 0.25): How far the camera goes, in units of the distance to the nearest point (radians for orbits). A move that would show more than the picture and its depth hold is made smaller; the log and the camera path say by how much.
- **frames** (`Int`, default 72): Frames to render from a single still. With several images, one frame per image.
- **fps** (`Float`, default 24.0): Frame rate of the result.
- **easing** (`String`, default smooth): Speed along the path.
- **loop** (`String`, default none): ping-pong goes out and back; loop returns to the start with matching speed so the clip repeats.
- **depth_range** (`Float`, default 4.0, advanced): How much farther the farthest point is than the nearest. Larger = flatter background, stronger parallax on the foreground.
- **focus** (`Float`, default 2.0, advanced): Distance the camera orbits around (nearest point = 1); things there stay put.
- **fov** (`Float`, default 50.0, advanced): Horizontal field of view in degrees.
- **move_x** (`Float`, default 0.0, advanced): Custom move: sideways.
- **move_y** (`Float`, default 0.0, advanced): Custom move: down (positive) or up.
- **move_z** (`Float`, default 0.0, advanced): Custom move: forward (positive) or back.
- **turn** (`Float`, default 0.0, advanced): Custom move: pan in radians.
- **zoom** (`Float`, default 1.0, advanced): Crop in a little so moves show less of what lies outside the still.

## Outputs

- **video** (`Video`)
- **camera path (JSON)** (`String`)

Node type `graft.utils@1.0/ParallaxVideo`, category `video/parallax`.
