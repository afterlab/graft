"""Wan 2.2 Animate 14B (character animation and replacement; Wan-Video/Wan2.2 `wan/modules/animate/`, `wan/animate.py`,
Apache-2.0) and Wan 2.2 Animate-2 (diffusers `transformer_wan_animate_2.py`, Apache-2.0): the Wan I2V network of
`families/wan/network.py` with the Animate parts (`network.py`): the pose latents added to the video tokens, a
StyleGAN-style motion encoder over 512 x 512 face crops, a causal face encoder and a face cross-attention after every
fifth block. Family `wan21.animate`; preprocessing (pose rendering and face crops from a driving video) in
`preprocess.py`; nodes in `nodes.py`.
"""
