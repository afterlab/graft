# Solve cameras (Depth Anything 3)

The cameras and depth of every frame of one or more videos of one scene (an orbit around an object, takes at other heights), in one frame of reference, with the multi-view Depth Anything 3 checkpoints (DA3-LARGE-1.1 recommended). Gives the cameras Train splat needs, the frames and mattes joined in order, a seed point cloud from the depth inside the mattes, and a depth picture per frame. Frames that are not solved get cameras between the solved ones. For DA3-LARGE-1.1 the model card names Apache-2.0 and the authors' GitHub table CC BY-NC 4.0: commercial use is not settled.

## Inputs

- **frames** (`Image`): The first video's frames (for a splat: the eye-level orbit).
- **matte** (`Mask`, optional): Foreground of the first video (BiRefNet); none = the whole frame.
- **frames_2** (`Image`, optional): Video 2's frames (resized to the first video's size).
- **matte_2** (`Mask`, optional): Foreground of video 2.
- **frames_3** (`Image`, optional): Video 3's frames (resized to the first video's size).
- **matte_3** (`Mask`, optional): Foreground of video 3.
- **frames_4** (`Image`, optional): Video 4's frames (resized to the first video's size).
- **matte_4** (`Mask`, optional): Foreground of video 4.
- **frames_5** (`Image`, optional): Video 5's frames (resized to the first video's size).
- **matte_5** (`Mask`, optional): Foreground of video 5.
- **frames_6** (`Image`, optional): Video 6's frames (resized to the first video's size).
- **matte_6** (`Mask`, optional): Foreground of video 6.
- **model** (`ModelFile<annotator>`): A multi-view Depth Anything 3 checkpoint (model.safetensors of DA3-LARGE-1.1, DA3-BASE or DA3-SMALL).
- **max_frames** (`Int`, default 170): Frames solved at most (every n-th of each video); all views go through the network at once.
- **resolution** (`Int`, default 504): Side of the square the network sees (the release's 504).
- **pose** (`String`, default rays, advanced): rays solves the cameras from the ray maps (steadier all round a subject); camera reads the camera head (the release's default, faster, but it can take the back of a subject for its front).
- **reference** (`String`, default saddle_balanced, advanced): How the view the world frame is taken from is chosen (from three views on), by the release's rules.
- **confidence** (`Float`, default 55.0, advanced): Seed points: only depth above this percentile of the confidence.
- **max_points** (`Int`, default 150000, advanced): Seed points at most.
- **device** (`String`, default auto, advanced): auto uses the GPU when there is one.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **cameras** (`Opaque<graft.core.cameras>`)
- **frames** (`Image`)
- **mattes** (`Mask`)
- **depth** (`Image`)
- **info** (`String`)

Node type `graft.control@1.0/SolveCamerasDA3`, category `3d/splat`.
