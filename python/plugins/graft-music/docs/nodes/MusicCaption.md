# Build music caption

A structured music caption (genre, BPM, key, vocals, mood, ...) in the layout a music model reads, plus its BPM, key, time signature, language and duration as separate values for the model's metas inputs.

## Inputs

- **caption** (`String`, default "")
- **target** (`String`, default ace_step)

## Outputs

- **caption** (`String`)
- **bpm** (`Int`)
- **keyscale** (`String`)
- **time_signature** (`String`)
- **language** (`String`)
- **duration** (`Float`)

Node type `graft.music@1.0/MusicCaption`, category `music`.
