# Variation seed

Small changes to a picture you like: the sampler's starting noise is blended (spherical interpolation) from its own seed towards the noise of the variation seed. Strength 0 gives exactly the sampler's seed, 1 the variation seed's noise; about 0.05 to 0.3 keeps the composition. Noise added during sampling by ancestral and SDE samplers still comes from the sampler's seed.

## Inputs

- **model** (`Model<A>`)
- **variation_seed** (`Seed`, default {"mode": "random", "value": 0})
- **strength** (`Float`, default 0.1): Share of the second noise, 0 to 1.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/VariationSeed`, category `sampling/advanced`.
