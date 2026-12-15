# Sources: InfiniteTalk and MultiTalk

Code licence checked before porting: MeiGen-AI/InfiniteTalk (rev 50aa0a9) and MeiGen-AI/MultiTalk (rev c1ad840) are both
Apache-2.0 (LICENSE.txt of each repository); the weights' model cards say Apache-2.0 as well.

| File | Ported from | Licence |
|---|---|---|
| `network.py` | InfiniteTalk `wan/modules/multitalk_model.py` (WanAttentionBlock audio branch, AudioProjModel, the audio windows of WanModel.forward), `wan/modules/attention.py` (SingleStreamAttention, SingleStreamMutiAttention, RotaryPositionalEmbedding1D), `wan/utils/multitalk_utils.py` (get_attn_map_with_target, normalize_and_scale) | Apache-2.0 |
| `audio.py` | InfiniteTalk `generate_infinitetalk.py` (audio_prepare_single, loudness_norm, get_embedding, audio_prepare_multi), `src/audio_analysis/wav2vec2.py` (features resampled before the encoder) | Apache-2.0 |
| `nodes.py` | InfiniteTalk `wan/multitalk.py` (generate_infinitetalk: clip windows, reference frame, motion frames, person regions, clip stepping, trimming), MultiTalk `wan/multitalk.py` (its streaming conditioning on the last frames) | Apache-2.0 |
| `guidance.py` | InfiniteTalk `wan/multitalk.py` (the text / audio guidance mix) | Apache-2.0 |
| `family.py` | `generate_infinitetalk.py` defaults (shift 7 / 11, 40 steps, guidance 5 / 4, motion 9, 81 frames), `wan/configs/wan_multitalk_14B.py` (negative prompt) | Apache-2.0 |

The speech encoder is TencentGameMate/chinese-wav2vec2-base (MIT, its model card), run through transformers' Apache-2.0
`Wav2Vec2Model`. No watermark is applied upstream.

Left out: TeaCache and APG of the release (Graft has its own step cache and APG guider), the colour correction of each
clip against the reference (`match_and_blend_colors`, scikit-image LAB), the Kokoro text-to-speech front end, the
quanto int8 / fp8 checkpoints (`quant_models/`, optimum-quanto layouts) and the scene-cut video splitting.
