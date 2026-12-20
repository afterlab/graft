# Save video (file)

Encode the frames to `<prefix>_NNNNN.<ext>` in the output folder (ffmpeg): mp4 (H.264 yuv420p with fast start, H.265 or AV1 when the build has them), webm (VP9), animated gif, animated webp, apng, or ProRes in a mov (alpha plane with 4444 and an alpha mask). Quality 0-100 maps to CRF per codec (80 = CRF 25 for H.264, 27 for VP9). Odd sizes are padded to even. fps only sets the rate written (no resampling). Audio is muxed for mp4, webm and prores and left out, with a note, for gif, webp and apng. ping_pong appends the frames reversed (2n-2 frames); loop sets the play count of gif, webp and apng. A preset picks a ready-made delivery format.

Old workflows still run with this node, but it is hidden from Add Node: use Video from frames, then Save video.

## Inputs

- **frames** (`Image`)
- **FPS** (`Float`, default 24.0)
- **audio** (`File<audio/*>`, optional)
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

Node type `graft.media@1.0/SaveVideo`, category `video`.
