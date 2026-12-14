# Sources

- `graft_flux2/network.py`: the forward of diffusers' `Flux2Transformer2DModel` and its attention processors
  (`diffusers/models/transformers/transformer_flux2.py`, Copyright 2025 Black Forest Labs, The HuggingFace Team and The InstantX
  Team, Apache-2.0), re-written for Graft's patch points and attention call site; the network classes are diffusers' own. Key
  conversion: diffusers' `convert_flux2_transformer_checkpoint_to_diffusers` (Apache-2.0).
- `graft_flux2/adapter.py`, `graft_flux2/text.py`: token ids, packing, reference offsets and the Qwen3 prompt recipe follow diffusers'
  `Flux2KleinPipeline` (`diffusers/pipelines/flux2/pipeline_flux2_klein.py`, Apache-2.0); the empirical shift is black-forest-labs/flux2
  `sampling.py` (Apache-2.0), in `graft_core.sampling.model_sampling`.
- `graft_flux2/text.py` (dev recipe) and the Mistral-Small-3 encoder (`graft_core.text.encoders.mistral`): the system message, `[INST]` format, taps 10 / 20 / 30 and 512-token right padding follow diffusers' FLUX.2 dev pipeline (`pipeline_flux2.py`, Apache-2.0).
- `preview_matrices.json`: fitted by least squares from FLUX.2 VAE encodes of generated pictures (latent cell to the picture's mean
  colour at that cell).
