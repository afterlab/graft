"""Graft plugin SDK. Contract: docs/contracts/python-sdk.md."""

from graft.context import Context, EffectInfo, ModelEntry, ModelManager
from graft.decl import (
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
    views,
    w,
)
from graft.loaders import model_loader
from graft.memory import RESIDENCY, residency_input, residency_of, with_residency
from graft.opaque_registry import Bundle, opaque, opaque_classes
from graft.errors import Cancelled, Dependency, ModelLoadError, Unsupported, UserError
from graft.values import (
    CondEntry,
    ConditioningValue,
    FileValue,
    ImageValue,
    LatentValue,
    MaskValue,
    ModelDirRef,
    ModelFileRef,
    ModelHandle,
)

__version__ = "0.1.0"

__all__ = [
    "RESIDENCY",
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
    "ModelDirRef",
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
    "residency_input",
    "residency_of",
    "seed",
    "tvar",
    "views",
    "w",
    "with_residency",
]
