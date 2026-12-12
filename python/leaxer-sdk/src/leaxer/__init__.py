"""Leaxer plugin SDK. Contract: docs/contracts/python-sdk.md."""

from leaxer.context import Context, EffectInfo, ModelEntry, ModelManager
from leaxer.decl import (
    SAMPLERS,
    SCHEDULERS,
    In,
    Out,
    arch,
    comfy,
    declarations,
    node,
    seed,
    tvar,
    w,
)
from leaxer.loaders import model_loader
from leaxer.opaque_registry import Bundle, opaque, opaque_classes
from leaxer.errors import Cancelled, Dependency, ModelLoadError, Unsupported, UserError
from leaxer.values import (
    CondEntry,
    ConditioningValue,
    FileValue,
    ImageValue,
    LatentValue,
    MaskValue,
    ModelFileRef,
    ModelHandle,
)

__version__ = "0.1.0"

__all__ = [
    "SAMPLERS",
    "SCHEDULERS",
    "Bundle",
    "Cancelled",
    "CondEntry",
    "ConditioningValue",
    "Context",
    "Dependency",
    "EffectInfo",
    "FileValue",
    "ImageValue",
    "In",
    "LatentValue",
    "MaskValue",
    "ModelEntry",
    "ModelFileRef",
    "ModelHandle",
    "ModelLoadError",
    "ModelManager",
    "Out",
    "Unsupported",
    "UserError",
    "arch",
    "comfy",
    "declarations",
    "model_loader",
    "node",
    "opaque",
    "opaque_classes",
    "seed",
    "tvar",
    "w",
]
