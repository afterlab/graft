# Perth watermark detect

Read Perth's watermark score of a clip (the detector Chatterbox's watermark is made for): about 1 when the clip carries the watermark, about 0 when it does not. Speech only; heavy re-encoding or editing lowers the score.

## Inputs

- **audio** (`Audio`)
- **Watermark network** (`ModelDir<watermark>`): Perth's watermark network (perth-implicit in Models).

## Outputs

- **score** (`Float`)
- **watermarked** (`Bool`)

Node type `graft.tts@1.0/PerthDetect`, category `audio/speech`.
