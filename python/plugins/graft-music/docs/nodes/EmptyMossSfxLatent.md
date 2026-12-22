# Empty MOSS-SoundEffect latent

A zero audio latent for MOSS-SoundEffect. The model always works on 30 s of sound: the latent is that long whatever `seconds` is. Wire `seconds` to Text encode (MOSS-SoundEffect) and to the end of Trim audio, which cuts the decoded sound to the asked length.

## Inputs

- **seconds** (`Float`, default 10.0): Length of the sound, 0.1 to 30 s.
- **batch** (`Int`, default 1, advanced)

## Outputs

- **latent** (`Latent<moss_sfx>`)
- **seconds** (`Float`)

Node type `graft.music@1.0/EmptyMossSfxLatent`, category `music/moss-sfx`.
