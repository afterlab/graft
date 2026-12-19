# Color match

Give the image the colour statistics of a reference: `mean_std` (per RGB channel mean and deviation), `reinhard_lab` (the same in Lab, Reinhard 2001), `mkl` (Monge-Kantorovich linear transport of the colour covariance, Pitie and Kokaram 2007) or `histogram` (per channel quantile matching). A batch of frames is matched frame by frame; one reference serves every frame, or the reference batch pairs with the frames. `strength` mixes with the original.

## Inputs

- **image** (`Image`)
- **reference** (`Image`)
- **method** (`String`, default mean_std)
- **strength** (`Float`, default 1.0): Share of the result, 0 to 1 (0 = the original).

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/ColorMatch`, category `image/adjust`.
