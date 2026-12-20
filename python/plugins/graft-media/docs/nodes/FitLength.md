# Fit audio length

Make the clip exactly this long: cut what is over and pad silence where it is short. The align choice says which side is cut or padded.

## Inputs

- **audio** (`Audio`)
- **seconds** (`Float`, default 10.0): Length of the result in seconds.
- **align** (`String`, default start): start keeps the beginning (cuts or pads the end); end keeps the end; center splits it.

## Outputs

- **audio** (`Audio`)

Node type `graft.media@1.0/FitLength`, category `audio/edit`.
