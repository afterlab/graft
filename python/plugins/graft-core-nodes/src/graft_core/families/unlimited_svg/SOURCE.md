# Sources

Unlimited-SVG is ported from the release baidu/Unlimited-SVG on Hugging Face at revision
`63a509cb38ff64917dbc76662bf2fdf4856e47b2` (MIT, code and weights). Its Python files are read as source; Graft never runs them.

- `encoder.py`: the DeepEncoder of `deepencoder.py`: the SAM ViT-B (`ImageEncoderViT`, `Block`, `Attention` with the
  decomposed relative positions, the window partition, the neck and the two downsampling convolutions `net_2`, `net_3`,
  `get_abs_pos_sam`), the CLIP-L that takes SAM's features as its patches (`VitModel`, `CLIPVisionEmbeddings`, `NoTPTransformer`,
  `get_abs_pos`, quick GELU), the `MlpProjector` (linear, 2048 to 1280) and the picture layout of
  `modeling_unlimitedsvg.py` (`UnlimitedSVGModel.forward`: CLIP's patch tokens beside SAM's, one `image_newline` after each row,
  the `view_seperator` last). Rewritten without the training paths; global attention runs in slices of rows. The state-dict names
  are the release's.
- `decoder.py`: the DeepSeek-V2 decoder of `modeling_deepseekv2.py` as this release configures it: no latent attention
  (`use_mla` false: transformers 4.46's Llama attention, `mha_eager`), rotary theta 10000, RMSNorm, the first layer dense, then the
  MoE (`MoEGate`: softmax scores, greedy top 6 of 64, no renormalisation, scale 1; `DeepseekV2MoE.moe_infer`, plus the 2 shared
  experts). The experts are stacked at load; the KV cache and the single-token path are Graft's.
- `processing.py`: the README's preparation (`flatten_alpha`: alpha on white; `ImageOps.pad` to 2048 x 2048, bicubic, grey 127),
  `BasicImageTransform` (mean and std 0.5) and the prompt of `infer` (the `plain` conversation, `<image> SVG:`, 1057 picture
  tokens after the BOS); the answer is decoded with the special tokens kept, the end token taken off and the text stripped, as
  `infer` does.
- `nodes.py`: the README's generation settings (greedy, 30,000 new tokens, no repetition penalty, no n-gram ban) and its SVG
  extraction (the first `<svg ...>...</svg>`, parsed as XML).
- `tests/unlimited_svg_reference.py`: the release's code trimmed for the equality tests (the encoder and decoder classes as
  released; the cache-free forward and a greedy loop that recomputes every step).
