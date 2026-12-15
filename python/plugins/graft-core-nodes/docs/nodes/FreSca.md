# FreSca (frequency-scaled guidance)

Scale the CFG difference separately in low and high spatial frequencies. Needs a negative prompt and CFG above 1.

## Inputs

- **model** (`Model<A>`)
- **scale_low** (`Float`, default 1.0)
- **scale_high** (`Float`, default 1.25)
- **freq_cutoff** (`Int`, default 20): Half-width of the low-frequency square, in frequency cells of the latent.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/FreSca`, category `sampling/guidance`.
