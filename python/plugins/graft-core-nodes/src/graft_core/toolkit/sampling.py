"""What a family's network adapter and the sampler's extensions are written with.

An adapter (`graft_core.toolkit.family.NetworkAdapter`) makes one network call. An extension is any object with methods of `Extension`: a factory
makes it for one run from a `SampleInfo`, registered for an extras key of a conditioning (`register_extension`) or for a hook that a node put on
a model (`register_hook`, `with_hook`). What a node puts on a prompt for the network itself goes through `with_inputs`, and the adapter names it
in `reads`. Give the title of your node: a setting that had no effect is named in a warning on the node.

A node that samples by itself calls `unread_settings` with its models and conditionings, which names the settings it does not read. It can use
the Sampler's own update rules (`SAMPLERS`: name -> `sample(denoise, x, sigmas, *, noise, callback, space)`, `space=FLOW` for a flow model) and
its CFG formula (`cfg_mix`).

A plugin adds an update rule of its own to the Sampler's list with `register_sampler`.

`SampleInfo`, `Region` and `GuideStep` are made by Graft and can gain fields; read them by name and do not build them."""

from __future__ import annotations

from graft_core.patches import PatchContext, point, run_blocks
from graft_core.sampling.cfg import cfg_mix
from graft_core.sampling.extensions import Extension, Region, SampleInfo, register_extension, register_hook, with_hook
from graft_core.sampling.guidance import GuideStep
from graft_core.sampling.model_sampling import ModelSampling
from graft_core.sampling.models import compute_dtype, expand_batch, size_ids
from graft_core.sampling.samplers import SAMPLERS, register_sampler
from graft_core.sampling.settings import unread as unread_settings
from graft_core.sampling.settings import with_inputs
from graft_core.sampling.space import FLOW
from graft_core.sampling.state import PartState, main_of

__all__ = ["PatchContext", "compute_dtype", "expand_batch", "run_blocks", "unread_settings"]
PROVISIONAL = ("Extension", "FLOW", "GuideStep", "ModelSampling", "PartState", "Region", "SAMPLERS", "SampleInfo", "cfg_mix", "main_of", "point",
               "register_extension", "register_hook", "register_sampler", "size_ids", "with_hook", "with_inputs")
