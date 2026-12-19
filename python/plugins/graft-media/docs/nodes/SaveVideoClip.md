# Save video clip

Encode a Video value to `<prefix>_NNNNN` as mp4, webm, gif, webp, apng or ProRes in the output folder, with its audio track when the format carries one, as Save video does. fps 0 writes the clip's own rate. A video still in its file (Load video clip in mode lazy) is streamed: decoded and encoded block by block, so its length is not limited by memory (ping_pong needs every frame in memory).

## Inputs

- **video** (`Video`)
- **FPS** (`Float`, default 0.0): Rate written; 0 = the clip's fps (no resampling).
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **format** (`String`, default mp4)
- **quality** (`Int`, default 80): 100 is visually lossless, 0 the smallest file.
- **codec** (`String`, default auto, advanced)
- **pixel_format** (`String`, default yuv420p, advanced)
- **preset** (`String`, default custom): A deliverable preset sets format, codec, quality and pixel format at once; custom uses the inputs below.
- **prores_profile** (`String`, default hq, advanced): ProRes profile (format prores).
- **alpha** (`Mask`, optional): Opacity per frame (1 = opaque) for ProRes 4444, animated WebP and APNG; a single mask applies to every frame.
- **loop** (`Int`, default 0, advanced): GIF, WebP and APNG: how many times it plays; 0 = forever.
- **ping_pong** (`Bool`, default false, advanced): Play forward then back: the frames are followed by the same frames reversed (without repeating the ends).
- **dither** (`String`, default bayer, advanced): GIF palette dither.
- **lossless** (`Bool`, default false, advanced): Animated WebP: lossless instead of quality-based.

## Outputs

- **file** (`File<video/*>`)

Node type `graft.media@1.0/SaveVideoClip`, category `video`.
