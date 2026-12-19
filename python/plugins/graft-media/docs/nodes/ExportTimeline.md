# Export timeline

Write the clips, in order, as an editing timeline for an editor: OpenTimelineIO (.otio, JSON) and/or a CMX 3600 EDL (.edl). One video track; a clip loaded from a file points at that file by name (put the files next to the timeline), other clips are listed without media. transition_frames adds a dissolve at each cut (centred on the cut in OTIO, starting at it in the EDL). Timecode is non-drop, at the first clip's frame rate (29.97 counts as 30); the EDL starts at 01:00:00:00.

## Inputs

- **video_a** (`Video`)
- **video_b** (`Video`, optional)
- **video_c** (`Video`, optional)
- **video_d** (`Video`, optional)
- **more** (`List<Video>`, optional): More clips after video_d, for example the scenes of Split scenes.
- **format** (`String`, default both)
- **title** (`String`, default Graft timeline)
- **transition_frames** (`Int`, default 0)
- **filename_prefix** (`String`, default timeline): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.

## Outputs

- **files** (`List<File<text/plain>>`)

Node type `graft.media@1.0/ExportTimeline`, category `video`.
