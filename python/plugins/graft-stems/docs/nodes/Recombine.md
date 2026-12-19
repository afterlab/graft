# Recombine stems

Mix separated stems back together, each with its own gain in dB (-96 mutes it). Stems that are not connected are left out. With prevent clip a sum above full scale is scaled down as a whole.

## Inputs

- **drums** (`Audio`, optional)
- **bass** (`Audio`, optional)
- **other** (`Audio`, optional)
- **vocals** (`Audio`, optional)
- **guitar** (`Audio`, optional)
- **piano** (`Audio`, optional)
- **Drums gain (dB)** (`Float`, default 0.0)
- **Bass gain (dB)** (`Float`, default 0.0)
- **Other gain (dB)** (`Float`, default 0.0)
- **Vocals gain (dB)** (`Float`, default 0.0)
- **Guitar gain (dB)** (`Float`, default 0.0)
- **Piano gain (dB)** (`Float`, default 0.0)
- **Prevent clipping** (`Bool`, default true)

## Outputs

- **audio** (`Audio`)

Node type `graft.stems@1.0/Recombine`, category `audio/stems`.
