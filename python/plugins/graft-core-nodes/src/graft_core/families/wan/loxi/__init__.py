"""Loxi-Edit (Soul-AILab/Loxi-Edit, Apache-2.0): reference-guided character replacement in a video, four steps per chunk of
one latent frame, on the Wan 2.1 T2V 1.3B network. The reference picture's latent and the driving video's latents are extra
tokens of the self-attention (with their own rotary offsets), the keys and values of earlier chunks are kept per denoising step,
and two experts share the steps (high noise down to t = 834, low noise below). The text context is a fixed tensor of the release
(`replace.npz`), so there is no text encoder.
"""
