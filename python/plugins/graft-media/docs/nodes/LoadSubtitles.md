# Load subtitles

Read an SRT or WebVTT file into cues. The cues output is the JSON string subtitle nodes pass around; text is every cue one after another; segments, starts and ends hold one entry per cue, so a Map node can run a subgraph on each cue. offset moves every time by that many seconds.

## Inputs

- **file** (`File<text/*>`)
- **offset** (`Float`, default 0.0): Seconds added to every time (negative = earlier).

## Outputs

- **cues** (`String`)
- **text** (`String`)
- **segments** (`List<String>`)
- **starts** (`List<Float>`)
- **ends** (`List<Float>`)

Node type `graft.media@1.0/LoadSubtitles`, category `video/subtitles`.
