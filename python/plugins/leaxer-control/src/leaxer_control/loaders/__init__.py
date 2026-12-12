"""Model loaders of the control plugin (registered with `lx.model_loader` on import)."""

from leaxer_control.loaders.controlnet import LOADER as CONTROLNET_LOADER
from leaxer_control.loaders.controlnet import controlnet_descriptor, detect_controlnet, load_controlnet

__all__ = ["CONTROLNET_LOADER", "controlnet_descriptor", "detect_controlnet", "load_controlnet"]
