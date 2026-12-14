# Demucs sources

Copied from facebookresearch/demucs, v4 branch (MIT, `LICENSE-demucs` at the pack root):

- `htdemucs.py`, `transformer.py`, `spec.py`: unchanged except imports; `htdemucs.py` has a stub `wiener` (Wiener filtering belongs to the
  non-complex-as-channels models, which are not ported).
- `hdemucs.py`: the layers the hybrid-transformer model uses (`HEncLayer`, `HDecLayer`, `MultiWrap`, `ScaledEmbedding`, `pad1d`); the v3
  `HDemucs` class is left out.
- `parts.py`: the `BLSTM`, `DConv`, `LocalState` and rescale helpers of upstream's `demucs.py`; the v2/v3 `Demucs` network and its `julius`
  dependency are left out.
- `utils.py`: `unfold` and `center_trim` only.
- `states.py`, `apply.py`: Graft's own. `states.py` reads a released `.th` file with an allow-listed unpickler (the class path of upstream's
  `HTDemucs` maps to the vendored class; any other global is refused), so the `demucs` package is never imported. `apply.py` is the same
  procedure as upstream's `apply_model` (segments with a triangular cross-fade, seeded random shifts, bags) with cancel checks.

Weights (not part of the repository): the released checkpoints `htdemucs`, `htdemucs_ft` (four files) and `htdemucs_6s` from the Demucs release
files, MIT.
