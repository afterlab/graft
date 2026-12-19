# Load video clip

Open a video file as a Video value: frames [frames, height, width, 3] in 0..1, the frame rate, and the matching audio when the file has any. Range, every nth frame and resize are applied while decoding, as in Load video. Mode lazy (the default) keeps the frames in the file until a node reads them, so a clip of any length loads at once: Save and Preview video clip stream it with bounded memory, and Split video into chunks cuts it for a Map. Mode memory decodes the range here (it must fit the memory budget).

## Inputs

- **file** (`File<video/*>`)
- **start_frame** (`Int`, default 0): First source frame to keep.
- **frame_count** (`Int`, default 0): Frames to keep after every_nth; 0 = to the end.
- **every_nth** (`Int`, default 1): Keep one frame out of this many (the fps is divided by it).
- **resize** (`String`, default none)
- **width** (`Int`, default 0)
- **height** (`Int`, default 0)
- **Force FPS** (`Float`, default 0.0, advanced): Resample to this frame rate first; 0 = the source rate.
- **mode** (`String`, default lazy): lazy: frames are read from the file when a node needs them; memory: decode them now.

## Outputs

- **video** (`Video`)

Node type `graft.media@1.1/LoadVideoClip`, category `video`.
