# DyPE (beyond-native resolution)

Render a rotary DiT (FLUX.1, FLUX.2, Krea 2, Qwen-Image, Z-Image) above the size it was trained at: the position embedding is extrapolated (YaRN, NTK or position interpolation) for each axis larger than the base size, strongly at the noisy start and back to native for the last steps (kappa = lambda_s * t^lambda_t), so the layout stays one picture and the detail stays sharp. At or below the base size on both sides the model runs unchanged.

## Inputs

- **model** (`Model<A>`)
- **method** (`String`, default yarn): yarn: interpolate only the slow frequencies (best); ntk: raise the rotary base; pi: shrink positions.
- **base_size** (`Int`, default 1024): The model's native side in pixels (1024 for most; Qwen-Image 1328).
- **lambda_s** (`Float`, default 1.0, advanced): Strength of the extrapolation at the first step (kappa at t = 1).
- **lambda_t** (`Float`, default 2.0, advanced): How fast it falls back to native over the run (0 keeps it constant).
- **attention_scale** (`Bool`, default true, advanced): YaRN's attention temperature 0.1 ln(s) + 1, decaying with kappa.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/DyPE`, category `sampling/resolution`.
