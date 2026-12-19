# Reframe

Crop a batch of frames to 9:16, 4:5, 1:1 (or 16:9, 3:4) with a window that follows a subject: pass the SAM 3 or person-detection masks, one per frame. The window path is smoothed over time (and can be speed-limited) and stays inside the frame. The crop windows come out as JSON.

## Inputs

- **image** (`Image`)
- **fps** (`Float`, default 24.0): Frame rate, for the smoothing time.
- **aspect** (`String`, default 9:16): Aspect ratio of the result.
- **subject** (`Mask`, optional): The subject to follow, one mask per frame: SAM 3 masks, or the mask of Detect (a person model) run on each frame (Map, then List to Batch). One mask applies to every frame. While nothing is found the window glides from the last position to the next one; when nothing is found in the whole clip, or without a mask, it stays centred.
- **zoom** (`Float`, default 1.0): 1 keeps the largest window that fits; higher crops tighter around the subject.
- **smoothing** (`Float`, default 0.6): Seconds of smoothing of the camera path; 0 follows every frame.
- **max_speed** (`Float`, default 0.0, advanced): Fastest pan in windows per second; 0 = unlimited.
- **follow** (`String`, default centroid, advanced): Follow the centre of mass of the mask or the centre of its bounding box.
- **threshold** (`Float`, default 0.5, advanced): Mask value counted as subject.
- **height** (`Int`, default 0, advanced): Height of the result in pixels (width follows the aspect, rounded to even); 0 keeps the window's own size.

## Outputs

- **image** (`Image`)
- **crop windows (JSON)** (`String`)

Node type `graft.utils@1.0/Reframe`, category `video/reframe`.
