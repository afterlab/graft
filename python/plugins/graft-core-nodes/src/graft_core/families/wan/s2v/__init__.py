"""Wan 2.2 S2V 14B, speech to video (Wan-Video/Wan2.2 `wan/modules/s2v/`, `wan/speech2video.py`, Apache-2.0): the Wan
DiT of `families/wan/network.py` with the S2V parts (`network.py`): a causal audio encoder over the 25 hidden states of
wav2vec2-large (`audio.py`, shared with InfiniteTalk), audio cross-attention injected after 12 blocks, a pose
conditioning encoder, the reference picture and the FramePack-packed motion latents of the previous clip as extra tokens
at model time 0. Family `wan21.s2v` (the Wan 2.1 VAE latent); nodes in `nodes.py`.
"""
