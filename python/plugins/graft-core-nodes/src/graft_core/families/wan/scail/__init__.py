"""SCAIL-2 (zai-org/SCAIL-2, Apache-2.0): pose- and mask-driven character animation and replacement on a Wan 2.1 14B
network: the reference picture as one more frame before the clip, the pose video at half size as extra tokens with their
own RoPE offsets, and colour-coded masks of the characters through a mask embedding. Runs on the shared Wan family
(arch wan21) through its own loader and network subclass."""
