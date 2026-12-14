"""Vision inputs of the text runtime and the image encoders (docs/contracts/families.md, "Text encoders").

- `processing`: the Qwen2.5-VL, Qwen3-VL and Qwen3.5 image and video processors (transformers classes from the
  vendored `preprocessor_config.json` / `video_preprocessor_config.json`), pad-token expansion
  (`grid.prod() // merge**2` per image), modality token types, pictures from Graft image values.
- `resize`: per-recipe picture rules (an area target with a multiple, MiniMax-H3's canvas, stretch and cover crop,
  RGBA over white) and MiniMax-H3's reference-video frame sampling.
- `towers`: VL vision towers attached to a decoder-LLM encoder (`attach`) and the stand-alone image encoders CLIP
  ViT-H, SigLIP and SigLIP2 (`load_image_encoder`, `encode_images`), transformers classes built from the header.
"""
