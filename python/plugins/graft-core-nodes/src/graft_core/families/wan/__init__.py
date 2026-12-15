"""Wan 2.1 and Wan 2.2 video DiTs: text to video (1.3B, 14B, Wan 2.2 A14B with its two experts), image to video and
first/last frame to video (14B, Wan 2.2 I2V A14B) and Wan 2.2 TI2V 5B (text or image to video on the 48-channel Wan 2.2
latent). One network (`network.py`, the reference Wan model of Wan-Video/Wan2.1 and Wan2.2, Apache-2.0, with its
attention and block loop on the shared call sites) serves every variant; the sizes come from the file.

Two families by latent space: `wan21` (the 16-channel Wan 2.1 VAE: Wan 2.1 and Wan 2.2 A14B) and `wan22` (the 48-channel
Wan 2.2 VAE: TI2V 5B). Text is umT5-XXL (`text.py`), image conditioning the CLIP ViT-H tower of the text package.
"""
