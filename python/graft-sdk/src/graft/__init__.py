"""Graft plugin SDK. Contract: docs/contracts/python-sdk.md.

What a plugin may use is `__all__`: those names stay as they are in all of 0.1.x. What `PROVISIONAL` lists works too and may change in any
release. The modules the names come from (`graft.memory`, `graft.values`, ...) are private."""

from graft.context import Context, EffectInfo, ModelEntry, ModelManager, Sink
from graft.decl import (
    In,
    Out,
    arch,
    arch_spec,
    category_label,
    comfy,
    declarations,
    declare_card,
    declare_model,
    model_rule,
    node,
    refs,
    seed,
    tvar,
    views,
    w,
)
from graft.deprecation import deprecated
from graft.folders import model_folders
from graft.loaders import lookup as lookup_loader
from graft.loaders import model_loader
from graft.machine import RamInfo, ram_info
from graft.memory import RESIDENCY, hold_cache, is_out_of_memory, is_streamed, module_device, residency_input, residency_of, with_residency
from graft.opaque_registry import Bundle, opaque, opaque_classes
from graft.errors import Cancelled, Dependency, GraftError, ModelLoadError, Unsupported, UserError
from graft.preview import latent_rgb
from graft.values import (
    REGIONAL,
    REGIONAL_MASK,
    AudioValue,
    CondEntry,
    ConditioningValue,
    FileValue,
    ImageValue,
    LatentValue,
    MaskValue,
    ModelDirRef,
    ModelFileRef,
    ModelHandle,
    VideoSource,
    VideoValue,
)

__version__ = "0.1.0"

# For every plugin to try, and not promised: the next 0.1.x may change them, and its changelog then says so. `Context.stream` and `Out.when` are members.
PROVISIONAL = ("Context.audio_chunk", "Context.stream", "In.plugin_choices", "Out.when", "comfy", "hold_cache", "lookup_loader", "model_folders", "node.names_in",
               "node.references", "node.text_through", "refs")

# `Bundle`, `declarations` and `opaque_classes` can still be imported, but they are plumbing and not promised.
# `__version__` is promised as a name: the SDK's version, `major.minor.patch`.
__all__ = [
    "REGIONAL",
    "REGIONAL_MASK",
    "RESIDENCY",
    "AudioValue",
    "Cancelled",
    "CondEntry",
    "ConditioningValue",
    "Context",
    "Dependency",
    "EffectInfo",
    "FileValue",
    "GraftError",
    "ImageValue",
    "In",
    "LatentValue",
    "MaskValue",
    "ModelDirRef",
    "ModelEntry",
    "ModelFileRef",
    "ModelHandle",
    "ModelLoadError",
    "ModelManager",
    "Out",
    "RamInfo",
    "Sink",
    "Unsupported",
    "UserError",
    "VideoSource",
    "VideoValue",
    "__version__",
    "arch",
    "arch_spec",
    "category_label",
    "declare_card",
    "declare_model",
    "deprecated",
    "is_out_of_memory",
    "is_streamed",
    "latent_rgb",
    "model_loader",
    "model_rule",
    "module_device",
    "node",
    "opaque",
    "ram_info",
    "residency_input",
    "residency_of",
    "seed",
    "tvar",
    "views",
    "w",
    "with_residency",
]
