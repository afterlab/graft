# Denoise (video)

Reduce grain and sensor noise before restoration (ffmpeg). hqdn3d is fast spatio-temporal, atadenoise averages neighbouring frames and keeps still areas clean, nlmeans is the slow, best-preserving choice. `strength` 0..1 scales each filter's own parameters; 0 returns the frames unchanged. Temporal methods work on a batch of consecutive frames.

## Inputs

- **frames** (`Image`)
- **method** (`String`, default hqdn3d)
- **strength** (`Float`, default 0.4): 0 (unchanged) to 1 (heavy grain).

## Outputs

- **frames** (`Image`)

Node type `graft.restore@1.0/TemporalDenoise`, category `restore/prepass`.
