"""Wan Fun (aigc-apps/VideoX-Fun, Apache-2.0): Wan 2.2 Fun Control (a control video's latent concatenated to the noisy
latent, a reference picture as one more token frame) and Fun Control-Camera (Plücker camera rays through a small
adapter, added to the patch embedding), for the 5B (Wan 2.2 VAE) and A14B (Wan 2.1 VAE, two experts) networks. They
run on the shared Wan family (archs wan21 / wan22) through their own loader and network subclass; the conditioning
node builds the inputs the network concatenates itself."""
