# Sources

SenseNova U1.6 is ported from OpenSenseNova/SenseNova-U1 at commit `79389c582e6afa887207f0a377762b31c305c5de` (Copyright
OpenSenseNova, Apache-2.0; the weights are Apache-2.0 too).

- `network.py`: the NEO-unify 8B-MoT of `src/sensenova_u1/models/neo_unify/`: the Qwen3 decoder with understanding and
  generation weights in every layer (`modeling_qwen3.py`: `Qwen3Attention.forward_und` / `forward_gen`, the split head with its
  time and space halves, the "keep frequency range" rotary tables at theta 5e6 and 1e4, `create_block_causal_mask`), the NEO
  vision embedding (`modeling_neo_vit.py`: patch 16, GELU, the 2-D rotary embedding in float32, the 2 x 2 merge), the timestep and
  noise-scale embedders and the pixel head (`modeling_fm_modules.py`: `TimestepEmbedder`, `ConvDecoder`). Rewritten without
  transformers' model classes and the training paths; the state-dict names are the release's.
- `sampling.py`: `t2i_generate`, `it2i_generate` and `interleave_gen` of `modeling_neo_chat.py`: the prefixes, the picture
  positions (`get_thw_indexes`, `_build_t2i_image_indexes`), the step (`_t2i_predict_v`: x prediction, v = (x - z) / max(1 - t,
  t_eps)), the guidance of each loop, the noise scale by resolution, greedy text and the re-reading of a made picture in the
  interleaved loop. The timestep shift is core's `uniform` scheduler at the release's shift (`_apply_time_schedule`, the same
  numbers).
- `conversation.py`: the `neo1_0` template (`conversation.py`, FastChat's MPT style) and the queries the loops build.
- `config.py`: `SYSTEM_MESSAGE_FOR_GEN` (`utils.py`), `smart_resize` (`utils.py`, from Qwen2.5-VL), the buckets
  (`sensenova_u1/utils/resolutions.py`: `calculate_image_size`), the editing script's input budget and output size
  (`examples/editing/inference.py`), the interleave size rule and defaults (`examples/interleave/inference.py`,
  `self_correction.py`) and the t2i defaults (`examples/t2i/inference.py`).
- `lora_keys.py`: the release's LoRA names (`sensenova_u1/utils/lora.py`) and the ComfyUI files' names of the same tensors.
- `tests/sensenova_reference.py`: the release's code trimmed for the equality tests (Apache-2.0 header kept).
