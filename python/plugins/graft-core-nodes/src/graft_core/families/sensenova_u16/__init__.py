"""SenseNova U1.6 (OpenSenseNova, NEO-unify 8B-MoT): one Qwen3-8B mixture of transformers for text and pixels, without a VAE
or a separate vision encoder. Every decoder layer has a second set of weights for the picture being made; a NEO vision
embedding reads pictures, a convolutional pixel head writes them, and flow matching runs in pixel space.

The network and the loops are ported from OpenSenseNova/SenseNova-U1 (Apache-2.0, SOURCE.md). The family's nodes run the
denoising loop themselves over the language model's cached prefix (the conditioning is a KV cache, not a tensor the shared
Sampler carries); the schedule is core's `uniform` scheduler at the release's shift.
"""
