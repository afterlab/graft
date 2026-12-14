"""Graft FLUX.2 pack: the FLUX.2 family on the core pack's shared nodes. The FLUX.2 VAE itself lives in the core pack
(`graft_core.components.vae.flux2`) so every pack that uses it (MOSS-Image, FLUX 3) shares one loader; this pack declares
how its files are recognised."""
