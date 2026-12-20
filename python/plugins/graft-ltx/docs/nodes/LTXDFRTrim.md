# LTX DFR trim

Cut a DFR canvas back to the requested length (the canvas is padded to whole keyframe segments, and doubles with every temporal round): the video to the frames asked for, the audio to the same duration. Then Split audio-video latent and decode.

## Inputs

- **latent** (`Latent<ltx2>`)
- **DFR keyframes** (`Opaque<graft.ltx.dfr_keyframes>`)

## Outputs

- **latent** (`Latent<ltx2>`)

Node type `graft.ltx@1.0/LTXDFRTrim`, category `video/ltx`.
