# Join video chunks

Concatenate every chunk of a job, in order and without re-encoding, into <prefix>_NNNNN in the output folder, with the source video's sound for the same time range (or the audio file given, or none). Wire the Map's file list into chunks so it runs after them. A chunk that is not finished (it failed, or the run was stopped) is named in the error; run the graph again and only the missing chunks are made.

## Inputs

- **job** (`String`): The job output of Split video into chunks.
- **chunks** (`List<File<video/*>>`): The files of Save video chunk (the Map's output): joining waits for them.
- **filename_prefix** (`String`, default ""): May name sub-folders (a/b/name); empty = the job's name.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **sound** (`String`, default source): source: the original sound of the chunked range.
- **audio** (`File<audio/*>`, optional): Use this sound instead (cut or padded to the video's length).
- **keep_chunks** (`Bool`, default true): Keep the chunk files after joining (a later run with the same job reuses them).

## Outputs

- **file** (`File<video/*>`)

Node type `graft.media@1.0/JoinVideoChunks`, category `video`.
