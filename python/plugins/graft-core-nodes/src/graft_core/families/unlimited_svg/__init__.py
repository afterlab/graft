"""Unlimited-SVG (Baidu, MIT): any picture redrawn as an editable SVG by a DeepSeek-OCR network. A DeepEncoder (SAM ViT-B, then
CLIP-L/14 over SAM's features, a linear projector) turns the picture, padded to 2048 x 2048, into 1,057 embeddings; a DeepSeek-V2
mixture-of-experts decoder without MLA (0.5 B parameters active per token) writes the SVG after them, greedily by default.

The network, the picture preparation and the prompt are adapted from the release's own code (SOURCE.md); generation runs on the core
text runtime's loop (`graft_core.text.generate`) with this family's KV cache.
"""
