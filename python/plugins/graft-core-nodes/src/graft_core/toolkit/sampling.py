"""What a family's network adapter and the sampler's extensions are written with.

An adapter (`graft_core.toolkit.family.NetworkAdapter`) makes one network call. An extension is any object with methods of `Extension`: a factory
makes it for one run from a `SampleInfo`, registered for an extras key of a conditioning (`register_extension`) or for a hook that a node put on
a model (`register_hook`, `with_hook`). Give the title of your node: a setting that had no effect is named in a warning on the node. A node
that samples by itself calls `unread_settings` with its models and conditionings, which names the settings it does not read.
`SampleInfo`, `Region` and `GuideStep` are made by Graft and can gain fields; read them by name and do not build them."""

from __future__ import annotations

from graft_core.flux.sampling import image_ids as flux_image_ids, pack as flux_pack
from graft_core.patches import PatchContext, point, run_blocks
from graft_core.sampling.extensions import Extension, Region, SampleInfo, register_extension, register_hook, with_hook
from graft_core.sampling.guidance import GuideStep
from graft_core.sampling.model_sampling import ModelSampling
from graft_core.sampling.models import compute_dtype, expand_batch, size_ids
from graft_core.sampling.settings import unread as unread_settings
from graft_core.sampling.state import PartState, main_of

__all__ = ["Extension", "GuideStep", "ModelSampling", "PartState", "PatchContext", "Region", "SampleInfo", "compute_dtype", "expand_batch",
           "flux_image_ids", "flux_pack", "main_of", "point", "register_extension", "register_hook", "run_blocks", "size_ids", "unread_settings",
           "with_hook"]
