# Conditioning set mask

Limit a conditioning to a mask: at sampling its prediction counts only where the mask is (soft edges blend), with the given strength. Combine it with other masked prompts and one unmasked prompt (Combine conditioning): the unmasked one fills what the masks leave. On SD 1.x, SDXL, FLUX.1 and Z-Image the regions share one picture (each region's part reads its own prompt in attention). mask_bounds runs the model on the mask's bounding box only on other models (more detail for small regions); default lets it see the whole picture.

## Inputs

- **conditioning** (`Conditioning<A>`)
- **mask** (`Mask`)
- **strength** (`Float`, default 1.0): Weight of this prompt under its mask (1 = normal).
- **set_cond_area** (`String`, default default)

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/ConditioningSetMask`, category `conditioning`.
