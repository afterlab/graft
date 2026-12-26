# Make material

Put a PBR material together from its maps. Only the base colour is needed: a map that is not given is flat, half rough (0.5), unoccluded, at the middle height and not metal. The other maps are resized to the base colour's size; a grey map is the mean of the picture's channels.

## Inputs

- **Base colour** (`Image`)
- **normal** (`Image`, optional): Tangent-space normal map.
- **height** (`Image`, optional): Height (saved as 16-bit).
- **roughness** (`Image`, optional)
- **AO** (`Image`, optional): Ambient occlusion.
- **metallic** (`Image`, optional)
- **normal_convention** (`String`, default opengl): Which way the normal map's green points: up the picture (OpenGL, glTF, Blender) or down (DirectX, Unreal).
- **tiling** (`Int`, default 1): How often the material repeats across a surface.

## Outputs

- **material** (`Opaque<graft.media.material>`)

Node type `graft.media@1.0/MakeMaterial`, category `image/io`.
