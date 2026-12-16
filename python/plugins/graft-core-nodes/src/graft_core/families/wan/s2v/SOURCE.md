# Sources: Wan 2.2 S2V

| File | Ported from | Licence |
|---|---|---|
| `network.py` | Wan-Video/Wan2.2 `wan/modules/s2v/model_s2v.py` (WanModel_S2V), `audio_utils.py` (CausalAudioEncoder, AudioInjector_WAN), `motioner.py` (FramePackMotioner), `s2v_utils.py` (rope_precompute), rev 1ea34ff | Apache-2.0 |
| `audio.py` | Wan-Video/Wan2.2 `wan/modules/s2v/audio_encoder.py` (wav2vec2 hidden states, 50 to 30 Hz interpolation, `get_audio_embed_bucket_fps`); the encoder is transformers' Apache-2.0 `Wav2Vec2Model` | Apache-2.0 |
| `nodes.py` | Wan-Video/Wan2.2 `wan/speech2video.py` (clip length 80, 73 motion frames, the reference / motion / pose conditioning, decode behind the motion frames) | Apache-2.0 |
| `family.py` | `wan/configs/wan_s2v_14B.py` (shift, steps, guide, negative prompt) | Apache-2.0 |

Checked offline: the network against the official `WanModel_S2V` on tiny random weights on CPU (flash attention replaced
by SDPA), with and without motion frames: relative max difference 2.2e-7 and 2.4e-7
(`dev/graft_core_dev/families/wan_s2v.py`, `oracle()`).

The release's pose path (`cond_encoder` over pose-video latents) and the 16 fps audio bucketing are kept; the reference
picture is cover-cropped (the release resizes and centre-crops the same way). No watermark is applied upstream.
