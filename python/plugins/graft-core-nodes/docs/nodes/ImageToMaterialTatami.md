# Image to material (Tatami)

Make the five maps of a PBR material from one picture of a surface, seen straight from above: base colour (without light and shadow), normal, height, roughness and ambient occlusion. Comfy Tatami's five LoRAs run on Qwen-Image-Edit 2509, one step each, at the picture's own size (made for 1024 to 2048 pixels). Tile keeps the maps seamless when the picture is; turn it off for a picture whose edges do not join. Put the maps together with Make material: the normal map is OpenGL (green points up).

## Inputs

- **image** (`Image`): One picture of a surface.
- **model** (`Model<A>`): Qwen-Image-Edit 2509.
- **Base colour LoRA** (`ModelFile<lora>`): comfy_tatami_basecolor.safetensors
- **Normal LoRA** (`ModelFile<lora>`): comfy_tatami_normal.safetensors
- **Height LoRA** (`ModelFile<lora>`): comfy_tatami_height.safetensors
- **Roughness LoRA** (`ModelFile<lora>`): comfy_tatami_roughness.safetensors
- **AO LoRA** (`ModelFile<lora>`): comfy_tatami_ao.safetensors
- **Albedo conditioning** (`Conditioning<A>`): marigold_v2_albedo_conditioning.safetensors
- **Depth conditioning** (`Conditioning<A>`): marigold_v2_depth_conditioning.safetensors
- **Normals conditioning** (`Conditioning<A>`): marigold_v2_normals_conditioning.safetensors
- **Albedo VAE** (`Vae<A>`): marigold_v2_albedo_vae.safetensors
- **Depth VAE** (`Vae<A>`): marigold_v2_depth_log_stage2_vae.safetensors
- **Normals VAE** (`Vae<A>`): marigold_v2_normals_vae.safetensors
- **Tile left to right** (`Bool`, default true): The picture's left and right edges join.
- **Tile top to bottom** (`Bool`, default true): The picture's top and bottom edges join.

## Outputs

- **Base colour** (`Image`)
- **normal** (`Image`)
- **height** (`Image`)
- **roughness** (`Image`)
- **AO** (`Image`)

Node type `graft.core@1.0/ImageToMaterialTatami`, category `image/io`.
