"""Anima: an anime image model on the Cosmos-Predict2 2B DiT, with Qwen3 0.6B text states mapped onto T5 token ids by
an LLM adapter that ships inside the diffusion model file, and the Qwen-Image VAE (the Wan 2.1 VAE, `components/vae/wan.py`).

Files: `network.py` (the DiT and the LLM adapter in the original key layout), `inspect.py` (header facts and config from
shapes), `text.py` (prompt encoding: Qwen3 states and T5 ids), `adapter.py` (the sampler's network call), `lora_keys.py`,
`nodes.py` and `family.py` (the FamilySpec). Sources and licences: SOURCE.md.
"""
