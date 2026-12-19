# Mix audio list

Play a list of clips together. Every clip gets the same gain; clip n starts n times the stagger after the first.

## Inputs

- **audios** (`List<Audio>`)
- **Gain each (dB)** (`Float`, default 0.0)
- **stagger** (`Float`, default 0.0): Seconds between the starts of consecutive clips.
- **Prevent clipping** (`Bool`, default true)

## Outputs

- **audio** (`Audio`)
- **duration** (`Float`)

Node type `graft.media@1.0/MixList`, category `audio/edit`.
