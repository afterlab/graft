"""For Graft's own packs only: what one or two of them need of the core pack beyond `graft_core.toolkit`.

Nothing here is for other plugins, and nothing is promised: it may change in any release, because the packs ship with the core pack.
`graft check` refuses the module in a plugin that is not named `graft.*`."""

from __future__ import annotations

from graft_core.components.onnx import WHOLE, use_device
from graft_core.components.quant.compressed import compressed_tensors_state, hold_quantized
from graft_core.configs import clip_tokenizer
from graft_core.families.sd15.checkpoint import yaml_prediction
from graft_core.flux.sampling import image_ids as flux_image_ids, pack as flux_pack
from graft_core.loading.pickled import refused as pickle_refused, unreadable as pickle_unreadable
from graft_core.text.loader import encoder_bytes, vision_projector
from graft_core.video.ffmpeg import configured as configured_tool, hint as tool_hint, version as tool_version
from graft_core.video.tiling import device_budget, room_for

__all__ = ["WHOLE", "clip_tokenizer", "compressed_tensors_state", "configured_tool", "device_budget", "encoder_bytes", "flux_image_ids", "flux_pack",
           "hold_quantized", "pickle_refused", "pickle_unreadable", "room_for", "tool_hint", "tool_version", "use_device", "vision_projector",
           "yaml_prediction"]
