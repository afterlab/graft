# MMAudio sources

Vendored from hkchengrex/MMAudio (MIT, `LICENSE-mmaudio` at the pack root), with imports changed to `graft_mmaudio`:

- `net/`: the multimodal flow transformer (`networks.py`, `transformer_layers.py`, `low_level.py`, `embeddings.py`, `rotary_embeddings.py`,
  `sequence_config.py`, `distributions.py`). `flow_matching.py` is not carried over: the Euler loop lives in `pipeline.py` (the reference
  imports `torchdiffeq` for an adaptive mode this pack does not offer).
- `vae/`: the audio VAE (`vae.py`, `vae_modules.py`, `edm2_utils.py`); only the decoder is used.
- `synchformer/`: the Synchformer visual feature extractor (MIT, `LICENSE-synchformer`).
- `vocoder/bigvgan/` and `vocoder/bigvgan_v2/`: BigVGAN (16 kHz) and BigVGAN v2 (44.1 kHz, 128 bands, 512x) generators with the torch alias-free
  activations (MIT, `LICENSE-bigvgan`, NVIDIA). `vocoder/__init__.py` holds their inference configs.
- `clip/`: `model.py` is a re-expression of open_clip's ViT-H-14-378-quickgelu in open_clip's parameter names (MIT, `LICENSE-open-clip`);
  `tokenizer.py` is adapted from open_clip's SimpleTokenizer (itself from openai/CLIP, MIT) with the bundled BPE merge list.

Graft's own: `load.py` (finding and reading the files, layout detection from tensor shapes), `pipeline.py` (frame preparation, Euler sampling with
classifier-free guidance, decoding) and `nodes.py`. No `mmaudio`, `open_clip`, `torchdiffeq`, `hydra` or `torchvision` package is imported;
every checkpoint is read weights-only.

Weights (not part of the repository): the flow transformer, audio VAE, vocoder and Synchformer from the MMAudio release files, the vocoder of the
44.1 kHz mode from nvidia/bigvgan_v2_44khz_128band_512x, and the DFN5B CLIP ViT-H/14 image and text towers from apple/DFN5B-CLIP-ViT-H-14-378
(`open_clip_pytorch_model.bin`, a pickle that is read weights-only). Check each model card for the weights' licence terms before redistributing
them; Graft downloads nothing by itself.
