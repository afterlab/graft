"""InfiniteTalk and MultiTalk (MeiGen-AI, Apache-2.0): audio-driven talking video on Wan 2.1 I2V 14B. The Wan DiT with an
audio branch (`network.py`: audio projection, per-block audio cross-attention, label RoPE for two people) loaded from the
base Wan file plus the InfiniteTalk / MultiTalk file (`loaders.py`), speech features of chinese-wav2vec2-base at 25 per
second (`audio.py`, the loader shared with S2V), the text and audio guidance of the release (`guidance.py`) and the
nodes (`nodes.py`): one clip of 81 frames at a time, later clips continuing from the last frames of the video so far.
Family `wan21.infinitetalk` (the Wan 2.1 VAE latent).
"""
