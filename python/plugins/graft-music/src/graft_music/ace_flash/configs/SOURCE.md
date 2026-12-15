# ACE Music V1 Flash: sources and licences

Code ported from the official repository [ACE-Music/ACE-Music-V1-Flash](https://github.com/ACE-Music/ACE-Music-V1-Flash)
(Apache-2.0), revision 6a0c54cd3d9cb151e62017e076d1668f530188eb:

| Graft file | Upstream file(s) |
|---|---|
| `lm.py` | `acemusic/backend/pytorch/lm_transformers.py`, `loop_boundary.py`, `acemusic/lm/loop_config.py`, `acemusic/lm/stages.py` |
| `contract.py` | `acemusic/lm/contract.py`, `acemusic/lm/conditions.py`, `acemusic/lm/stages.py`, `acemusic/options.py` |
| `dit.py` | `acemusic/backend/pytorch/dit.py`, `dit_model.py`, `dit_tower.py`, `dit_sampling.py`, `dit_noise.py`, `acemusic/solver.py` |
| `decoder.py` | `acemusic/backend/pytorch/audio_decoder.py`, `audio_decoder_model.py` (from EAR_VAE2, Apache-2.0, revision a0a2f6537037e86391c63e72915913c3d1c4d2ce) |
| `timeline.py` | `acemusic/timeline.py` |
| `quant.py` | the compressed-tensors 0.17 layouts (Apache-2.0): `compressors/pack_quantized/helpers.py`, `compressors/mx_utils.py` |

The Qwen3.5 decoder layers are transformers' classes (Apache-2.0). Not ported: the DSpark draft model, SheetSage2
covers (its custom code states no licence), vLLM, MLX and C++ backends, the language detection of the DiT language line
(py3langid).

`lm.json`, `dit.json`, `decoder.json` and `loop.json` are the release's `lm/config.json`, `dit/config.json`,
`decoder/config.json` and `lm/loop/config.json` (ACE-Music/ACE-Music-V1-Flash on Hugging Face), used when a folder
lacks its own. The weights are under the ACE Music V1 Flash Community License (commercial use under a revenue
threshold, attribution); users bring their own files.

Watermark: the official pipeline applies none; Graft adds none.
