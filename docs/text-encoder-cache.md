# Text-encoder output cache

Encoding a prompt is deterministic for a given encoder, recipe, token sequence and LoRA patch set, so Graft keeps the
result and skips the encoder when the same encode comes again: the same prompt across seeds, the empty or negative prompt
of every run, a prompt re-run after the encoder was unloaded.

- **What is cached:** every decoder-LLM encode (`encode_with`: Z-Image, Qwen-Image, Krea, FLUX.2, Gemma / Mistral based
  families) and the FLUX.1 T5 + CLIP-L encode.
- **Key:** the encoder (file content hash, layers, storage, quantisation), the LoRA patched key, the recipe id, version and tap
  spec, the rendered prompt text, picture and video contents, the content hash of every `embedding:name` the prompt names,
  and the transformers version. Changing any of them is a new entry.
- **Tier 1, RAM:** least recently used by bytes, 2 GB. It shrinks when the host's available RAM falls below 6 GB and is
  empty at 2 GB, so the cache never competes with model loading.
- **Tier 2, disk:** safetensors files in `cache/te` of the user data folder (`GRAFT_TE_CACHE_DIR` overrides it), 5 GB, the
  least recently accessed removed first. An entry above 1 GB is not written to disk.
- **Before the encoder loads:** the cache is checked before the model manager is asked for the encoder, and text encoder
  loaders no longer load the file themselves, so a run whose encodes all hit never loads the encoder.
