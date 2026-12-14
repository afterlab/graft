"""Wan MAGREF (MAGREF-Video/MAGREF, Apache-2.0): any-reference video generation on the Wan 2.1 I2V 14B network. Up to eight
subject pictures are laid out on one white canvas at the video size; the canvas is the first frame of the image-to-video
conditioning, its region mask (1 where a picture is, 0 on the padding) the first frame of the frame mask, and its CLIP
ViT-H tokens the image branch. The checkpoint has the I2V 14B layout, so Load Wan model and the Wan sampler path load and
run it unchanged; this folder adds the conditioning node (`nodes.py`) and the canvas layout (`compose.py`).
"""
