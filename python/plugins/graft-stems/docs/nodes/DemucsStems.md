# Separate stems (Demucs)

Split a track into drums, bass, other and vocals with Demucs v4 (htdemucs; htdemucs_ft when its four files sit in one folder), or into six with htdemucs_6s, which also fills guitar and piano. With a four-source model guitar and piano are silent. Outputs are 44.1 kHz stereo. Checkpoints are read without importing the demucs package. Runs offline.

## Inputs

- **audio** (`Audio`)
- **model** (`ModelFile<stems>`)
- **shifts** (`Int`, default 1, advanced): Random time shifts averaged per segment; 0 is faster, more is slightly better.
- **overlap** (`Float`, default 0.25, advanced): Share of a segment that the next one covers again, 0 to 0.9.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}, advanced): Draws the time shifts.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **drums** (`Audio`)
- **bass** (`Audio`)
- **other** (`Audio`)
- **vocals** (`Audio`)
- **guitar** (`Audio`)
- **piano** (`Audio`)

Node type `graft.stems@1.0/DemucsStems`, category `audio/stems`.
