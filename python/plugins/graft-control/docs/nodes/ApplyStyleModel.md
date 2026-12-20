# Apply style model (FLUX.1 Redux)

Add the style of a picture to a FLUX.1 conditioning: Redux turns the encoder's 729 SigLIP tokens into 729 text-width tokens appended to every entry's T5 tokens. multiply scales the tokens by strength; attn_bias adds log(strength) to how strongly the image tokens are attended to. Chain to add more pictures.

## Inputs

- **conditioning** (`Conditioning<flux1>`)
- **Style Model** (`Opaque<graft.control.style_model>`)
- **CLIP Vision Output** (`Opaque<graft.control.clip_vision_output>`)
- **strength** (`Float`, default 1.0): How strongly the style guides: a factor (1 = as trained), applied as strength_type says.
- **strength_type** (`String`, default multiply): multiply scales the style tokens; attn_bias scales how much the image attends to them (the tokens keep their values).

## Outputs

- **conditioning** (`Conditioning<flux1>`)

Node type `graft.control@1.0/ApplyStyleModel`, category `conditioning/style`.
