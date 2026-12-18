# Chatterbox sources

- `models/`: copied from resemble-ai/chatterbox at commit ab55923 (MIT, `LICENSE-chatterbox` at the pack root): T3 (Llama 520M and GPT-2
  backbones, perceiver, conditioning encoder), S3Gen (CosyVoice-derived flow decoder, Apache-2.0 headers kept, and HiFT vocoder), the
  voice encoder, the tokenizers. Changes: imports; `librosa`, `torchaudio`, `scipy`, `einops`, `omegaconf`, `conformer`,
  `diffusers` and `huggingface_hub` calls replaced by `audio.py` (Graft's shared dsp module, a Kaldi filterbank, a silence trim and a
  BS.1770 loudness meter) and small local classes (`matcha/transformer.py` writes out diffusers' Attention, GELU and GEGLU with
  the same parameter names); T3's sampling loop is rewritten around a plain key/value cache (the upstream copy drove it through a
  generate() backend); the unused Matcha text encoder, decoder and conformer block are dropped.
- `models/s3tokenizer/s3tokenizer.py`: the `S3TokenizerV2` encoder of the s3tokenizer package (Apache-2.0, `LICENSE-s3tokenizer`),
  reduced to the single-window path and re-written without einops and librosa; parameter names unchanged.
- `perth.py`: resemble-ai/Perth (MIT, `LICENSE-perth`), the implicit watermarker. The network is re-written on torch's STFT. The
  weights are not in the pack: the declared model `perth-implicit` (kind `watermark`) is upstream's `perth_net_250000.pth.tar`
  (step 250000) and `hparams.yaml` at resemble-ai/Perth commit ff1c8ac, downloaded by Graft and read with the restricted
  unpickler (weights_only); only the encoder and decoder tensors are kept. Perth's code licence was checked first: MIT.
- `pipeline.py`, `nodes.py`: Graft's own (loading, reference conditioning, chunking, node shapes).
- Weights: ResembleAI/chatterbox (English: `ve`, `t3_cfg`, `s3gen`, `tokenizer.json`; multilingual V3: `t3_mtl23ls_v3` with the same `ve` and
  `s3gen`, `grapheme_mtl_merged_expanded_v1.json`, `Cangjie5_TC.json`) and ResembleAI/chatterbox-turbo (`t3_turbo_v1`, `s3gen_meanflow`,
  GPT-2 tokenizer files). All MIT. The safetensors twins of upstream's `.pt` files are used, so no pickle is read except the small
  built-in voice `conds.pt` and the Perth checkpoint, both loaded with the restricted unpickler.
