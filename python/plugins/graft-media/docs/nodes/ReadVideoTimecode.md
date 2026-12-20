# Read video timecode

Read the start timecode and the reel name stored in a video file (QuickTime timecode track or timecode / reel_name tags). Both are empty when the file has none; start_frame is the timecode as a frame count at the file's frame rate.

## Inputs

- **file** (`File<video/*>`)

## Outputs

- **timecode** (`String`)
- **reel_name** (`String`)
- **start_frame** (`Int`)
- **has_timecode** (`Bool`)

Node type `graft.media@1.0/ReadVideoTimecode`, category `video`.
