# Sources of Wan HuMo

| What | From | Licence |
|---|---|---|
| Network (`network.py`): the audio projection (`audio_proj_glob_{1,2,3,norm}.layer`), the per-block audio cross-attention wrapper (`norm1_audio`, `audio_cross_attn` with RMS-normed q and k, each latent frame's tokens attending to its 16 audio tokens) after the text cross-attention | Phantom-video/HuMo `humo/models/wan_modules/model_humo.py`, `humo/models/audio/audio_proj.py` | Apache-2.0 |
| Audio features (`audio.py`): Whisper-large-v3 encoder over 30 s windows, all hidden states, five averaged groups, 50 to 25 per second, 8-frame windows per latent frame with 3 leading zeros on frame 0 and +-2 frames after | Phantom-video/HuMo `humo/utils/audio_processor_whisper.py` | Apache-2.0 |
| Conditioning and guidance (`nodes.py`, `guidance.py`): reference pictures fitted on white and VAE-encoded one latent frame each after the clip; 17B: frame mask 1 on those frames and the zero-video latent elsewhere in the conditioning channels; 1.7B: reference latents over the last latent frames; the TIA / TA mixes, 17B's step_change rule; defaults (50 steps, shift 5, 97 frames at 25 fps, the scales) | Phantom-video/HuMo `humo/generate.py`, `humo/generate_1_7B.py`, `humo/configs/inference/*.yaml`, `scripts/infer_*.sh` | Apache-2.0 |
| Whisper encoder and log-mel features | transformers `WhisperEncoder`, `WhisperFeatureExtractor` | Apache-2.0 |

Changes: the zero-video latent is encoded from gray frames at the clip's size (the release loads precomputed 480p and 720p
tensors); the optional vocal separation of the release is not part of the node (separate the voice first if the track has
music). No watermark is applied upstream.
