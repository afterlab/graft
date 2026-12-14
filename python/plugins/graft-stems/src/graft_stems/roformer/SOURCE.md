# RoFormer sources

`model.py` is Graft's own single-file expression of the networks in lucidrains/BS-RoFormer (MIT, `LICENSE-bs-roformer`) and
ZFTurbo/Music-Source-Separation-Training (MIT, `LICENSE-msst`): the same layers, tensor names and computation, so the released checkpoints
load unchanged. Left out: training paths, PoPE, linear attention (a checkpoint that uses it is refused), several-stem heads (refused).
Replaced: `rotary-embedding-torch` (a small in-house rotary), `librosa.filters.mel` (the Slaney filter bank computed here),
`beartype` and `einops.layers`. `load.py` and `configs/` are Graft's own: the layout is read from tensor names and shapes, the STFT hop
and chunk length from the architecture's defaults or a Music-Source-Separation-Training YAML next to the weights.

Weights are not part of the repository: the released checkpoints come from their authors' pages.
