"""Wan HuMo (Phantom-video/HuMo, Apache-2.0): human video from text, reference pictures and audio. HuMo 17B is the Wan 2.1
14B network with 36 input channels (no CLIP branch) and HuMo 1.7B the Wan 2.1 1.3B one, each with an audio projection
and an audio cross-attention in every block (`network.py`). The audio is Whisper-large-v3 encoder states windowed per
latent frame (`audio.py`); the reference pictures are VAE latent frames appended after the video's (17B: in the
conditioning channels; 1.7B: written over the last latent frames). Guidance mixes the text, image and audio passes as the
release does (`guidance.py`).
"""
