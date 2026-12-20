# Timecode

Convert between a frame count and an SMPTE timecode at a frame rate. mode frame_to_timecode writes the timecode of `frame` (offset adds a start timecode, for example 01:00:00:00); timecode_to_frame reads `timecode` back into a frame count. Drop-frame (hh:mm:ss;ff) is for 29.97 and 59.94 fps and is chosen with drop_frame, or by a ';' in the text when reading.

## Inputs

- **mode** (`String`, default frame_to_timecode)
- **frame** (`Int`, default 0)
- **timecode** (`String`, default 00:00:00:00)
- **FPS** (`Float`, default 24.0)
- **drop_frame** (`Bool`, default false): Write drop-frame timecode (29.97 and 59.94 fps only).
- **offset** (`String`, default 00:00:00:00, advanced): Start timecode added when writing, subtracted when reading.

## Outputs

- **timecode** (`String`)
- **frame** (`Int`)

Node type `graft.media@1.0/Timecode`, category `video`.
