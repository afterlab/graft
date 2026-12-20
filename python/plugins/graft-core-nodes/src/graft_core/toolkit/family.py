"""Registering a model family and its VAE, so the shared nodes (latents, sampling, LoRA, VAE) serve it."""

from __future__ import annotations

from graft_core.components.vae.registry import VaeEntry, register_vae, vae_for
from graft_core.family.fitting import fitting, variant as fitting_variant
from graft_core.family.registry import FamilySpec, LatentLayout, NetworkAdapter, SamplingDefaults, TextSlot, find_family, register_family
from graft_core.loading.vae import encode as vae_encode

__all__ = ["FamilySpec", "LatentLayout", "NetworkAdapter", "SamplingDefaults", "TextSlot", "VaeEntry", "find_family", "fitting", "fitting_variant",
           "register_family", "register_vae", "vae_encode", "vae_for"]
PROVISIONAL = ("FamilySpec.activation", "FamilySpec.lora", "FamilySpec.lora_component", "FamilySpec.patch_points", "FamilySpec.preview",
               "FamilySpec.reference_nodes", "FamilySpec.references", "FamilySpec.tiny", "FamilySpec.token_extras", "fitting", "fitting_variant")
