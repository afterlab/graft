# Place audio at

Put the clip on a silent track at the offset (seconds). Length 0 makes the track just long enough; a set length cuts whatever falls past it.

## Inputs

- **audio** (`Audio`)
- **offset** (`Float`, default 0.0): Where the sound begins, in seconds.
- **length** (`Float`, default 0.0): Length of the result in seconds; 0 = just long enough.

## Outputs

- **audio** (`Audio`)

Node type `graft.media@1.0/PlaceAt`, category `audio/edit`.
