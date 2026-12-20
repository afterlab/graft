# Apply IP-Adapter

Prompt with reference images through an IP-Adapter: the positive side gets the image tokens, the negative the uncond tokens. Weight types steer where the reference acts (style_transfer, composition, ...). Chain to stack.

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`, optional): Receives the uncond image tokens. A negative that bypasses this node runs without image attention (a stronger effect).
- **IP-Adapter** (`ModelFile<ipadapter>`)
- **CLIP vision** (`ModelFile<clip_vision>`): The adapter's image encoder: ViT-H for the SD 1.x and SDXL adapters, ViT-L/14 for the FLUX adapter.
- **images** (`Image`): One or more reference images (a batch).
- **image_weights** (`String`, default "", advanced): Comma-separated weight per reference image; empty = all 1.
- **combine** (`String`, default concat): How several references merge: concat (all tokens), average, or norm_average (weights normalised).
- **weight** (`Float`, default 1.0): How strongly the picture guides: a factor on its attention (1 = as trained, below 0 pushes away).
- **weight_type** (`String`, default linear): Weight per block: linear everywhere, eased along the blocks, weak or strong parts, or the InstantStyle style / composition blocks (SDXL). SD 1.x takes no InstantStyle types. FLUX takes linear and the eased types along its 19 double blocks.
- **weight_composition** (`Float`, default 1.0, advanced): The composition weight of style_and_composition.
- **start_percent** (`Float`, default 0.0): The adapter starts at this share of the schedule (in model time).
- **end_percent** (`Float`, default 1.0)
- **attn_mask** (`Mask`, optional): Where the reference applies (frame space).
- **crop** (`String`, default center, advanced): How a reference meets the encoder's square input: center crop, pad, or stretch.
- **noise** (`Float`, default 0.0, advanced): Noise in the uncond image instead of zeros.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)

Node type `graft.control@1.0/ApplyIPAdapter`, category `conditioning/ip-adapter`.
