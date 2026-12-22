# Overtone sources

Adapted (not copied as a package) from fakerybakery/overtone @ 61fa5b7069d7b17a7230debda6c37b4e92a8534e (Apache-2.0; the licence text is
`LICENSE-overtone` at the pack root):

- `network.py`: `overtone/blocks.py` (RMSNorm, the timestep embedder, rotary, axial block, FiLM residual block) and `overtone/models.py`
  (`DualScaleConvAxialDiT` as `DualScaleNet`, `UniformConvAxialDiT` as `UniformNet`, the two configs as one `Config`). The tensor names are
  the release's, so its safetensors files load as they are. The attention is PyTorch's `scaled_dot_product_attention` as in the release. The
  random initialisation of the training code (zeroed modulation, random band positions) is not kept: every tensor comes from the file.
- `spectral.py`: `overtone/spectral.py` (RMS normalisation, the noise envelope, the Mid/Side cubic-compressed STFT and its inverse),
  `OvertoneFlowModel.enhance_spec / enhance_wav` of `overtone/models.py` (the prior and the Euler steps; the midpoint solver of the release is not
  offered) and `Overtone.enhance` of `overtone/inference.py` (2.72 s chunks, a quarter overlapped, Hann ramps, the seed counted up per chunk).
  Beyond the release: audio shorter than 4096 samples is padded with silence for the transform and cut back (the release's STFT cannot take
  it); the noise is drawn on the CPU from a seeded generator (the release draws it on the device), so a seed gives the same sound on any
  machine but not the release's own sound for that seed.
- `loaders.py`, `nodes.py`: Graft's own. The sizes come from the tensor shapes; the JSON beside a file (`overtone-base.json`) adds the time
  window and has to agree with them. Input of any rate and channel count is brought to 48 kHz stereo with Graft's polyphase resampler (the
  release decodes through PyAV's resampler).
- Not ported: the release's file reading and writing, command line and Gradio demo, `from_pretrained`, training.
- Weights: mrfakename/overtone @ f6ae5200978ede7c4ed02b84cbb1ddc78d3a1806 (Apache-2.0, not gated): `overtone-base.safetensors`,
  `overtone-small.safetensors` (fp16) and their JSON files.
- `tests/overtone_reference.py` holds the release's classes unchanged (imports between its files removed) as the reference for the tests.
