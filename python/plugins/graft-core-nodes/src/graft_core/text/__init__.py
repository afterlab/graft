"""Text encoders and the decoder-LLM runtime (docs/contracts/families.md, "Text encoders").

`spec` (the dataclasses family recipes are written against), `api` (load / encode / encode_with / inspect, frozen
since T1: additions only), `registry` (encoder families, header detection, the recipe registry), `load` (transformers
text-model classes on the meta device, filled through the quant interface), `run` (taps, padding, positions,
batching, post modes), `tokenize` (vendored tokenizers with golden-id self-checks), `recipe` (render helpers),
`nodes` (LoadTextEncoder), `generate` (LLM generation, a stub until its package lands). Owner: the TXT lane.
"""
