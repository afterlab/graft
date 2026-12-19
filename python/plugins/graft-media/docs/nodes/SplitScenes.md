# Split scenes

Cut a video into its shots. A cut is a jump between neighbouring frames (mean difference of 64x64 thumbnails, 0..1) above the threshold; scenes shorter than min_scene_frames are not split off. Gives the scenes as a list (feed it to Concat videos or Export timeline), the first frame of each scene and the count. Audio is cut with the picture.

## Inputs

- **video** (`Video`)
- **threshold** (`Float`, default 0.15): Lower finds more cuts.
- **min_scene_frames** (`Int`, default 8)

## Outputs

- **scenes** (`List<Video>`)
- **first_frames** (`List<Int>`)
- **count** (`Int`)

Node type `graft.media@1.0/SplitScenes`, category `video`.
