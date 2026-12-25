# Comfy Tatami

Comfy Tatami turns one picture of a surface into the maps of a PBR material: base colour, normal, height, roughness and ambient occlusion.
It is five LoRAs of Comfy Org, one per map, made from Marigold v2 (Huawei Bayer Lab) for Qwen-Image-Edit 2509. Each map takes one step of the
model, so a material takes five steps. Pack `graft-core-nodes` (family `qwen_image`); the material nodes are in `graft-media`.
[SOURCE.md](../../python/plugins/graft-core-nodes/src/graft_core/families/qwen_image/SOURCE.md) lists what came from where.

**Licence.** Apache-2.0 for the base, the LoRAs, the VAEs and the stored prompts; nothing is gated. The text template draws its texture
with MiniMax H3-Image, whose licence has limits ([MiniMax H3](minimax-h3.md)).

## Files

| Role | Where | Notes |
|---|---|---|
| Base | `diffusion_models/` | Qwen-Image-Edit 2509: `qwen_image_edit_2509_int8_convrot.safetensors` (20.50 GB) of `Comfy-Org/Comfy-Tatami`, or `Qwen-Image-Edit-2509-Q4_K_M.gguf` (13.07 GB) of `QuantStack/Qwen-Image-Edit-2509-GGUF` |
| Five LoRAs | `loras/` | `comfy_tatami_basecolor`, `_normal`, `_height`, `_roughness`, `_ao` (1.70 GB each, rank 128) |
| Three VAEs | `vae/` | `marigold_v2_albedo_vae`, `marigold_v2_depth_log_stage2_vae`, `marigold_v2_normals_vae` (254 MB each): the Qwen-Image VAE's layout with other weights |
| Three stored prompts | `embeddings/` | `marigold_v2_albedo_conditioning`, `_depth_`, `_normals_` (about 2.5 MB each): no text encoder is needed |

Graft offers all of them when they are missing, and the base that fits the card.

## Nodes

- **Image to material (Tatami)** (`ImageToMaterialTatami`): the picture, the 2509 model, the five LoRAs, and the three stored prompts and
  VAEs. It gives the five maps as pictures. Tile left to right and Tile top to bottom keep the maps seamless when the picture is.
- **Load conditioning** (`LoadConditioning`): a stored prompt, a safetensors file with one tensor `conditioning` of 1 x tokens x 3584.
- **Seamless tiling** (`SeamlessTiling`) for the models of Qwen-Image and MiniMax H3-Image, and **Seamless tiling (VAE)**
  (`SeamlessTilingVAE`) for any picture or video VAE: the edges of what they make join. Each axis has its switch.
- **Offset image** (`ImageOffset`): moves a picture around its edges. At 50 % the edges meet in the middle, where a seam shows.
- **Make material**, **Preview material** and **Save material** put the maps together, show them on a sphere, a plane or a cube and write
  them as PNG files (the height in 16 bits) with a `material.json`.

## How the maps are made

| Map | LoRA | Prompt and VAE | What is made of the decoded picture |
|---|---|---|---|
| Base colour | `basecolor` | albedo | linear light to sRGB |
| Roughness | `roughness` | albedo | grey |
| Normal | `normal` | normals | every vector set to length one |
| Height | `height` | depth | the model's log depth turned round and stretched to 0..1: the highest point is white |
| AO | `ao` | depth | grey |

- **One step.** The picture's latent goes in without noise at time 0.5 and the model answers with the way to the map's latent (sigmas 0.5, 0).
  The published workflow also sets a flow shift of 1.73; with the sigmas given it changes nothing, so the node has no such input.
- **The normal map is OpenGL**: green points up the picture, as glTF and Blender take it. Make material has it as its default.
- **The same picture gives the same maps.** There is no seed: the picture is encoded to the mean of the VAE's distribution. Marigold v2
  draws a random sample there.
- **Size.** The maps have the picture's size, with sides rounded to 16 pixels by resizing (cropping would break a tile). The LoRAs were
  trained on 1024-pixel cuts of 2048-pixel renders.
- **Seamless tiling** is Graft's own: in every layer the picture is read in blocks that see their surroundings around the edge, and the
  VAE sees the other side of the picture at each edge. It costs little for the VAE and more attention calls in the model; no token or
  pixel is added to the result. Switched off, the result is bit for bit the one without the node.

## Workflows

- **Comfy Tatami picture to material** (`tatami-image-to-material`): a texture (`examples/input/pebbles.jpg`, the pebbles of the Comfy Tatami
  page) to the five maps, Preview material and Save material.
- **Comfy Tatami text to material** (`tatami-text-to-material`): MiniMax H3-Image draws a texture that tiles from a text (6 steps, CFG 1), the
  seam check shows it moved by half, and the same five steps make the material. Keep the frame of the prompt: "Seamless tileable
  texture, flat top-down orthographic view of …, even soft lighting, no vignette, no perspective".

## What ran

On a 24 GB card, both templates through their nodes. The peak is that of Image to material:

| Run | Base | Peak memory | Card limited to 12 GB |
|---|---|---|---|
| Pebbles, stratified sandstone and rusty metal of the Comfy Tatami page, 1024 x 1024 | int8 ConvRot (part of it streamed) | 19.0 GB | 10.2 GB (pebbles) |
| The same three | Q4_K_M GGUF | 17.8 GB | 11.3 GB (pebbles), the same five maps |
| The text template: river pebbles, 2048 x 2048 | int8 ConvRot (part of it streamed) | 18.7 GB | – |
| The same | Q4_K_M GGUF | 18.7 GB | – |

Cards of 8 GB were not tried. The 12 GB column is the same card with torch and Graft's model manager held to that much.

Beside the maps on the Comfy Tatami page, the pebbles and the sandstone have the same shapes, stones and layers in every map; the grey level of
the roughness differs a little. On the rusty metal the base colour, the roughness and the cracks agree, but the corrugation comes out flatter
in the normal map and with other contrast in the height: from a front view the model cannot tell well whether such a wave goes in or out, and it
answers differently for the two bases and with tiling on or off. The pictures were cut out of the page's sheets and scaled to 1024, so they are not
the exact files the authors ran.

With the tile switches on, the step across the edges stayed close to or under the largest step between neighbouring rows or columns inside the
map; on the metal's height map it was 6 and 14 times larger with the switches off (Q4_K_M runs). The texture the text template drew showed no seam in the seam check, nor did its five maps.

## Limits

- The picture should be taken straight from above in even light. Hard shadows and highlights stay partly in the maps.
- There is no metallic map: Comfy Tatami has none. Make material takes one from elsewhere.
- A photo whose edges do not join gets no seamless maps from the tile switches: turn them off for it.
- Seamless tiling does not reach a Fun ControlNet patch beside the model.
