"""For Graft's own packs only: what one or two of them need of the core pack beyond `graft_core.toolkit`.

Nothing here is for other plugins, and nothing is promised: it may change in any release, because the packs ship with the core pack.
`graft check` refuses the module in a plugin that is not named `graft.*`."""

from __future__ import annotations

from graft_core.components.onnx import WHOLE, use_device
from graft_core.components.quant.compressed import compressed_tensors_state, hold_quantized
from graft_core.configs import clip_tokenizer
from graft_core.families.h3 import for_packs as h3
from graft_core.families.sd15.checkpoint import yaml_prediction
from graft_core.flux.sampling import image_ids as flux_image_ids, pack as flux_pack
from graft_core.loading.pickled import refused as pickle_refused, unreadable as pickle_unreadable
from graft_core.loras.engine import plan as lora_plan, require_ok as lora_require_ok, with_patch as lora_with_patch
from graft_core.sampling.run import call_bytes, idle_models_leave
from graft_core.text.loader import encoder_bytes, vision_projector
from graft_core.video import process as media_process
from graft_core.video.reader import MAX_CHANNELS, FileReader, cut_sound, read_sound, stream_length
from graft_core.video.tiling import device_budget, room_for

__all__ = ["MAX_CHANNELS", "WHOLE", "FileReader", "call_bytes", "clip_tokenizer", "compressed_tensors_state", "cut_sound", "device_budget",
           "encoder_bytes", "flux_image_ids", "flux_pack", "h3", "hold_quantized", "idle_models_leave", "lora_plan", "lora_require_ok", "lora_with_patch",
           "media_process", "pickle_refused", "pickle_unreadable", "read_sound", "room_for", "stream_length", "use_device", "vision_projector",
           "yaml_prediction"]
