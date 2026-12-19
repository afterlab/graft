# Load image sequence

Read frame-numbered image files (shot.0101.png, shot_0101.tif, ...) as a batch of frames and a Video value at the given fps. Give one frame of the sequence in file (the rest of the set is found next to it), or a pattern path with #### or %04d where the number goes. first_frame and last_frame are frame numbers, not positions (0 = from the first / to the last file); step keeps every n-th number. A missing frame number stops the load with the numbers named, unless gaps is skip (the frame is left out) or hold (the previous frame repeats). All frames must have the same size. The mask is the files' alpha (1 = opaque, 1 where a file has none). first_number and timecode say where the loaded range starts, so a Save image sequence after the edit can keep the numbering. For pictures that are no sequence, use Load images from folder.

## Inputs

- **file** (`File<image/*>`, optional): Any frame of the sequence.
- **pattern** (`String`, default ""): Alternative to file: a path like /frames/shot.####.png or shot_%04d.tif.
- **FPS** (`Float`, default 24.0): Frame rate of the Video output and of the timecode.
- **first_frame** (`Int`, default 0): First frame number to load; 0 = the first file.
- **last_frame** (`Int`, default 0): Last frame number to load; 0 = the last file.
- **step** (`Int`, default 1): Keep one frame number out of this many.
- **gaps** (`String`, default error, advanced): What to do with missing frame numbers.

## Outputs

- **images** (`Image`)
- **mask** (`Mask`)
- **video** (`Video`)
- **frame_count** (`Int`)
- **first_number** (`Int`)
- **last_number** (`Int`)
- **timecode** (`String`)
- **width** (`Int`)
- **height** (`Int`)
- **missing** (`String`)

Node type `graft.media@1.0/LoadImageSequence`, category `image/io`.
