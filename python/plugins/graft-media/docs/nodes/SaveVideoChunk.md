# Save video chunk

Write one processed chunk of Split video into chunks into its job folder (inside the Map): the overlap frames are dropped (scaled when the processing changed the frame count), the segment is encoded without sound and marked finished once it is complete, so a later run skips it. All chunks of a job must use one format and codec, because Join video chunks copies them without re-encoding.

## Inputs

- **video** (`Video`)
- **job** (`String`): The job output of Split video into chunks.
- **index** (`Int`, default 0): The chunk's entry of Split's indexes list.
- **format** (`String`, default mp4): mp4 (H.264 or H.265), webm (VP9) or ProRes HQ in a mov.
- **quality** (`Int`, default 80): 100 is visually lossless, 0 the smallest file (mp4, webm).
- **codec** (`String`, default auto, advanced)
- **pixel_format** (`String`, default yuv420p, advanced)

## Outputs

- **file** (`File<video/*>`)

Node type `graft.media@1.0/SaveVideoChunk`, category `video`.
