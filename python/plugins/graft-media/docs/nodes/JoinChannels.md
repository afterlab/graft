# Join audio channels

Two clips become the left and right channel of one stereo clip (each is averaged to mono first; the shorter is padded with silence).

## Inputs

- **left** (`Audio`)
- **right** (`Audio`)

## Outputs

- **audio** (`Audio`)

Node type `graft.media@1.0/JoinChannels`, category `audio/edit`.
