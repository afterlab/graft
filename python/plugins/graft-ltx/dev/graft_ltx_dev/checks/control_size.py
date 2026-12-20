"""The size of an IC-LoRA's control video.

A LoRA that records `reference_downscale_factor` was trained on control videos that much smaller than the clip, placed over
the whole clip. A control video at another size is taken for the clip itself and copied.

- the factor is read from the file's metadata and reaches LTX frame guides through the model;
- the guide is encoded at that size, and at Downscale without such a LoRA;
- a guide at the wrong size is refused by the model call instead of being copied.
"""

from __future__ import annotations

import types

import torch


def run(family, ctx) -> list[str]:
    if family.NAME != "ltx2":
        return []
    import graft as g
    from graft_core.toolkit import family as registry  # the lookup the nodes call
    from graft_core.loras import side_inputs

    from graft_ltx import nodes
    from graft_ltx.dit.adapter import GUIDES, LtxAdapter
    from graft_ltx.lora import reference_scale

    problems: list[str] = []
    entry = side_inputs.read("ltx2", {"reference_downscale_factor": "2"}, [])
    half = side_inputs.with_inputs({"arch": "ltx2"}, {"name": "control", **(entry or {})})
    if reference_scale(half) != 2 or reference_scale({"arch": "ltx2"}) is not None:
        problems.append(f"control size: the LoRA's factor is read as {reference_scale(half)}, and {reference_scale({})} without a LoRA")

    sizes = []
    fake = types.SimpleNamespace(encode=lambda _m, x, check=None: (sizes.append(tuple(x.shape[-2:])), torch.zeros(1, 128, 2, x.shape[2] // 32, x.shape[3] // 32))[1])
    frames = [types.SimpleNamespace(role="control", pixels=torch.zeros(9, 128, 192, 3), frame=0, strength=1.0)]
    models = types.SimpleNamespace(materialize=lambda v: types.SimpleNamespace(module=None), use=lambda e: __import__("contextlib").nullcontext())
    run_ctx = types.SimpleNamespace(models=models, check_cancelled=None, log=__import__("logging").getLogger("control_size"))
    keep = registry.vae_for, nodes.map_guides
    registry.vae_for = lambda _d: fake
    nodes.map_guides = lambda _a, guides, n, **kw: nodes._mapper(guides, None, n, **kw)
    try:
        cond = g.ConditioningValue(arch="ltx2", entries=[g.CondEntry(cross_attn=torch.zeros(1, 4, 8))])
        latent = types.SimpleNamespace(parts={"video": torch.zeros(1, 128, 2, 4, 6)}, samples=None)
        call = lambda model, down: nodes.ltx_apply_guides(  # noqa: E731
            run_ctx, positive=cond, vae=types.SimpleNamespace(descriptor={}), latent=latent, guides=frames, downscale=down,
            model=None if model is None else types.SimpleNamespace(descriptor=model))["positive"].entries[0].extras[GUIDES][0]
        wired, plain, by_hand = call(half, 1), call(None, 1), call(None, 2)
    finally:
        registry.vae_for, nodes.map_guides = keep
    if sizes != [(64, 96), (128, 192), (64, 96)] or [m["scale"] for m in (wired, plain, by_hand)] != [2, 1, 2]:
        problems.append(f"control size: guides encoded at {sizes}, expected half, full and half of 128x192")

    net = types.SimpleNamespace(config=types.SimpleNamespace(cross_attention_dim=8),
                                rope=types.SimpleNamespace(prepare_video_coords=lambda n, f, h, w, dev, fps=24.0: torch.zeros(n, 3, f * h * w, 2)))
    adapter = LtxAdapter(net, torch.device("cpu"), descriptor=half)
    x = {"video": torch.zeros(1, 128, 2, 4, 6), "audio": torch.zeros(1, 128, 5)}
    t = {"video": torch.ones(1), "audio": torch.ones(1)}
    try:
        adapter(x, t, [types.SimpleNamespace(extras={GUIDES: [plain]}, cross_attn=None)])
        problems.append("control size: a full-size guide is accepted with a half-size LoRA")
    except g.UserError:
        pass
    return problems
