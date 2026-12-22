# Overtone restore audio

Restore compressed or band-limited audio (MP3, AAC, Ogg Vorbis, Opus, low-passed) to 48 kHz stereo of the same length: mono is copied to both sides, other rates are resampled first. Steps 1 to 8 (the release's 2 is the default; more is not better by itself). Audio longer than 2.7 s goes through in overlapping chunks. Experimental: the authors warn of audible artefacts.

## Inputs

- **model** (`Model<overtone>`)
- **audio** (`Audio`)
- **steps** (`Int`, default 2): Flow steps per chunk; each is one pass of the network.
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})

## Outputs

- **audio** (`Audio`)

Node type `graft.restore@1.0/OvertoneRestoreAudio`, category `restore/audio`.
