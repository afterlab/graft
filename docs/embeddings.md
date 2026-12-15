# Textual-inversion embeddings

Put embedding files in the `embeddings` model folder (any model folder's `embeddings/`, sub-folders allowed). They show up as kind
`embedding` in the Models window.

- Formats: A1111 `.pt` (`string_to_param`), diffusers `.bin` (`{token: tensor}`) and `.safetensors` (`emb_params`; SDXL files hold
  `clip_l` and `clip_g`). Pickle files load in safe mode (tensors only).
- The tower comes from the width: 768 = CLIP-L, 1280 = CLIP-G. An SDXL embedding with both feeds both encoders.
- Use `embedding:name` in a prompt (extension optional, any case), also inside weights: `(embedding:name:1.2)`. Each vector takes one of
  the 75 tokens of a chunk.
- Where it works: SD 1.5, SDXL and the CLIP-L part of FLUX.1 (the T5 text never sees it). T5 and LLM text encoders have no embeddings.
- Errors: a missing name is reported by name; an embedding that has no vectors for an encoder (for example a CLIP-L-only file in an SDXL
  prompt) says which encoder.
