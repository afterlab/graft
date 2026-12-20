# Split video into chunks

Cut a video into chunks of chunk_frames frames for a Map: each chunk is a Video of its own whose frames are read from the file only when the chunk is processed, so a clip of any length goes through the graph with the memory of one chunk. Overlap leads each chunk in with that many frames of the one before (context for temporal models; Save video chunk drops them). The job folder <outputs>/<job>-chunks keeps the plan and the finished chunks; with resume on, the chunks already saved are left out of the lists, so a stopped run carries on where it ended. Change the processing and the finished chunks stay as they were: turn resume off once (or use another job name) to redo them.

## Inputs

- **video** (`Video`)
- **chunk_frames** (`Int`, default 120): Frames per chunk (the last one is shorter).
- **overlap** (`Int`, default 0): Frames of the previous chunk each chunk starts with; dropped when it is saved.
- **job** (`String`, default ""): Name of the job folder in the output folder (a/b/name allowed); empty = the video file's name.
- **resume** (`Bool`, default true): Skip the chunks a previous run of the same job already saved; off starts the job over.

## Outputs

- **chunks** (`List<Video>`)
- **indexes** (`List<Int>`)
- **job** (`String`)
- **total** (`Int`)
- **remaining** (`Int`)

Node type `graft.media@1.0/SplitVideoChunks`, category `video`.
