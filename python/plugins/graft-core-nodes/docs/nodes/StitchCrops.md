# Stitch crops

Paste processed crops back into the base image, each resized to the region it was cut from and blended with its mask softened by `feather` pixels. The three lists pair up by position; an empty list leaves the base unchanged.

## Inputs

- **base** (`Image`)
- **images** (`List<Image>`)
- **masks** (`List<Mask>`)
- **crops** (`List<Opaque<graft.core.crop>>`)
- **feather** (`Int`, default 16)

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/StitchCrops`, category `detail/crop-stitch`.
