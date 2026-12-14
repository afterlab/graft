# Load video

Decode a video file (ffmpeg) into a batch of frames. The frame range (start, count, every nth frame) and a resize are applied while decoding; fps is the source fps divided by every_nth (or the forced fps). The audio output is the matching time range as FLAC, or a silent track of the same length when the file has no audio (has_audio is false). A batch above the memory budget is refused with a message naming every_nth, frame_count and resize.

## Inputs

- **file** (`File<video/*>`)
- **start_frame** (`Int`, default 0): First source frame to keep.
- **frame_count** (`Int`, default 0): Frames to keep after every_nth; 0 = to the end.
- **every_nth** (`Int`, default 1): Keep one frame out of this many (the output fps is divided by it).
- **resize** (`String`, default none)
- **width** (`Int`, default 0): Target width for to_width / to_size (0 on to_size keeps the aspect).
- **height** (`Int`, default 0): Target height for to_height / to_size.
- **Force FPS** (`Float`, default 0.0, advanced): Resample to this frame rate before the range is cut; 0 = the source rate.

## Outputs

- **frames** (`Image`)
- **FPS** (`Float`)
- **frame_count** (`Int`)
- **width** (`Int`)
- **height** (`Int`)
- **duration** (`Float`)
- **audio** (`File<audio/*>`)
- **has_audio** (`Bool`)
- **source** (`File<video/*>`)

Node type `graft.media@1.0/LoadVideo`, category `video`.
