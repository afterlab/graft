# Split material

The maps of a material as pictures (grey maps in all three channels; metallic is black where the material has none), its normal convention and its tiling.

## Inputs

- **material** (`Opaque<graft.media.material>`)

## Outputs

- **Base colour** (`Image`)
- **normal** (`Image`)
- **height** (`Image`)
- **roughness** (`Image`)
- **AO** (`Image`)
- **metallic** (`Image`)
- **normal_convention** (`String`)
- **tiling** (`Int`)

Node type `graft.media@1.0/SplitMaterial`, category `image/io`.
