"""Stand-in for the sampler hook of contract control-media.md section 8 inside a real worker process (CT7 gate runs only).

Lane nodes has not landed `leaxer_core.sampling.extensions`; the engine runs of CT7 therefore start the worker with a
`sitecustomize` (kept outside the repository) that calls `watch()`. Just before the worker executes its first
node, `seam_shim.install()` puts the section 8 API in place and, here, one wiring more: the real hook receives the
face crop through the `region` input of `Sampler`, which does not exist yet, so a `CropToMask` result is queued
and consumed by the next sampler call whose latent has the crop's output size. Once the real hook exists,
`install()` returns False and nothing is changed. No node imports this module.
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import logging
import os
import sys
from typing import Any

log = logging.getLogger("leaxer_control.engine_shim")
if os.environ.get("CT7_SHIM_LOG"):  # the worker's own log lines are not shown by `leaxer run`; this file is the gate's record
    _handler = logging.FileHandler(os.environ["CT7_SHIM_LOG"])
    _handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    log.addHandler(_handler)
    log.setLevel(logging.INFO)
EXECUTOR = "leaxer_worker.executor"
_CROPS: list[Any] = []
_LAST: list[Any] = []


def install() -> bool:
    """Install the stand-in and the crop to region wiring; False when the core pack has the real hook."""
    import torch

    from leaxer_control.tools import seam_shim

    _hard_cap(torch)
    if not seam_shim.install():
        return False
    from leaxer_core.mask import crop as crop_module
    from leaxer_core.sampling import nodes as sampler_nodes

    original_crop, inner = crop_module.crop_to_mask, sampler_nodes.sample

    def crop_to_mask(*args: Any, **kwargs: Any) -> Any:
        image, mask, region = original_crop(*args, **kwargs)
        _CROPS.append(region)
        return image, mask, region

    def sample(ctx: Any, *, latent: Any, region: Any = None, **kwargs: Any) -> Any:
        height, width = latent.samples.shape[-2:]
        if region is None:
            # the next queued crop, or the crop of a call that failed when the host retries it (a retry does not re-run CropToMask)
            head = next((c for c in _CROPS if (c.out_width, c.out_height) == (width * 8, height * 8)), None)
            if head is not None:
                _CROPS.remove(head)
                _LAST[:] = [head]
            elif _LAST and (_LAST[0].out_width, _LAST[0].out_height) == (width * 8, height * 8):
                head = _LAST[0]
            if head is not None:
                region = seam_shim.Region(head.x, head.y, head.width, head.height, head.image_width, head.image_height)
                log.info("stand-in hook: sampler region %dx%d+%d+%d of %dx%d", region.width, region.height, region.x, region.y,
                         region.frame_width, region.frame_height)
        keys = sorted({k for side in (kwargs.get("positive"), kwargs.get("negative")) if side is not None
                       for e in side.entries for k in (e.extras or {})})
        log.info("stand-in hook: sampler call latent %s region %s extras %s", tuple(latent.samples.shape), region, keys)
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats()
        try:
            result = inner(ctx, latent=latent, region=region, **kwargs)
            _LAST.clear()  # only a failed call is retried with the same crop
            return result
        except Exception as exc:
            log.info("stand-in hook: sampler call failed: %s: %s", type(exc).__name__, str(exc).splitlines()[0][:160] if str(exc) else "")
            raise
        finally:
            if cuda:
                log.info("stand-in hook: sampler call peak allocated %.2f GiB, reserved %.2f GiB", torch.cuda.max_memory_allocated() / 2**30,
                         torch.cuda.max_memory_reserved() / 2**30)

    crop_module.crop_to_mask, sampler_nodes.sample = crop_to_mask, sample
    for key, factory in list(seam_shim._FACTORIES.items()):
        seam_shim._FACTORIES[key] = _logged(key, factory)
    log.info("stand-in sampler hook installed (lane nodes has not landed the real one); sampler module %s id %x", sampler_nodes.__name__, id(sampler_nodes))
    return True


def _hard_cap(torch: Any) -> None:
    """`CT7_VRAM_CAP_MB`: make the emulated card a hard limit for the PyTorch allocator as well.

    The worker's `vram_budget_mb` only steers model placement; activations can still use the whole card. With this cap the
    allocator frees its cache and raises an out-of-memory error at the cap, as on a card of that size (CUDA context not counted)."""
    cap = os.environ.get("CT7_VRAM_CAP_MB")
    if not cap or not torch.cuda.is_available():
        return
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, int(cap) * 2**20 / total))
    log.info("stand-in hook: PyTorch allocator capped at %s MiB of %d MiB", cap, total // 2**20)


def _logged(key: str, factory: Any) -> Any:
    def build(info: Any, rows: list[Any]) -> Any:
        extension = factory(info, rows)
        log.info("stand-in hook: extension %r for %s %s latent %s region %s -> %s", key, info.arch, info.kind, tuple(info.latent_shape),
                 info.region, "built" if extension is not None else "none")
        return extension

    return build


class _Watch(importlib.abc.MetaPathFinder):
    """Runs `install()` once, just before the worker executes its first node.

    Installing while the plugins are being imported would import core modules in another order than the manifest
    was built in (the worker refuses a plugin whose declarations differ), so the install waits until every plugin is loaded."""

    def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
        if fullname != EXECUTOR:
            return None
        sys.meta_path.remove(self)
        spec = importlib.machinery.PathFinder.find_spec(fullname, path)
        if spec is None or spec.loader is None:
            return spec
        loader, run = spec.loader, spec.loader.exec_module

        def exec_module(module: Any) -> None:
            run(module)
            original = module.Executor._call
            done: list[bool] = []

            def call(self: Any, *args: Any, **kwargs: Any) -> Any:
                if not done:
                    done.append(True)
                    try:
                        install()
                    except Exception:  # the node will say the hook is missing
                        log.exception("stand-in sampler hook failed")
                return original(self, *args, **kwargs)

            module.Executor._call = call

        loader.exec_module = exec_module  # type: ignore[method-assign]
        return spec


def watch() -> None:
    sys.meta_path.insert(0, _Watch())
