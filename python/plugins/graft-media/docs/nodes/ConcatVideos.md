# Concat videos

Join clips one after another at the first clip's size and frame rate (other clips are resampled to that rate and fitted to the size: contain letterboxes, cover crops, stretch distorts). crossfade_frames dissolves each join over that many frames (the clips overlap, so the result is shorter by that much per join); the audio cross-fades with it and a clip without audio counts as silence.

## Inputs

- **video_a** (`Video`)
- **video_b** (`Video`, optional)
- **video_c** (`Video`, optional)
- **video_d** (`Video`, optional)
- **more** (`List<Video>`, optional): More clips after video_d, for example the scenes of Split scenes.
- **crossfade_frames** (`Int`, default 0): Frames of dissolve at each join; 0 = hard cut.
- **fit** (`String`, default contain, advanced): How a clip of another size is fitted.

## Outputs

- **video** (`Video`)
- **frame_count** (`Int`)

Node type `graft.media@1.0/ConcatVideos`, category `video`.
