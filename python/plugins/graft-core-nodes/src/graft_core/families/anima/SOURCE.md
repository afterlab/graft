# Sources of families/anima

Written from these Apache-2.0 sources (no code copied verbatim beyond the maths they define; no GPL source was read):

| What | Source |
|---|---|
| DiT blocks, AdaLN-LoRA, 3-D RoPE, patch embed / unpatchify, time embedding | diffusers 0.43 `models/transformers/transformer_cosmos.py` (`CosmosTransformer3DModel`), Apache-2.0 |
| Cosmos-Predict2 2B text-to-image config (rope scale 1 / 4 / 4, padding-mask channel, no learnable position embedding) | diffusers `scripts/convert_cosmos_to_diffusers.py` (`Cosmos-2.0-Diffusion-2B-Text2Image`), Apache-2.0 |
| LLM adapter (T5 token queries over Qwen3 states, RoPE on both sides, 512-token zero padding) | diffusers `models/condition_embedders/condition_embedder_anima.py` (`AnimaTextConditioner`), Apache-2.0 |
| Prompt encoding, latents, scheduler, CFG | diffusers `modular_pipelines/anima/*`; flow shift 3 from `scripts/convert_anima_to_diffusers.py` (`FlowMatchEulerDiscreteScheduler(shift=3.0)`), Apache-2.0 |
| Original network and key layout (`net.*`) | nvidia-cosmos/cosmos-predict2, Apache-2.0 |
| LoRA name map (diffusers aliases) | diffusers `loaders/lora_conversion_utils.py` (`_convert_non_diffusers_anima_lora_to_diffusers`), Apache-2.0 |

Weights are not part of Graft: the Anima release (circlestone-labs/Anima) is under the CircleStone Labs Non-Commercial License; the
user downloads it. Differences from diffusers: q/k RMSNorm epsilon 1e-6 as in the original network (diffusers' `Attention` uses 1e-5),
RoPE positions not capped at the trained 1920 pixels, model time passed in float32 (diffusers rounds it to the model dtype), and an
empty prompt is one zero token (diffusers masks a placeholder token; the adapter's output is the same).
