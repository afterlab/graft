"""SCAIL-2 inputs without a model: the colours of the masks in both modes (animation shows the reference's background,
replacement the driving clip's), the mask's latent channels, what replacement asks for, and the name of a mixed
quant file's storage, and the memory its extra tokens are planned with."""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch


def run(family, ctx) -> list[str]:
    if family.NAME != "wan":
        return []
    import graft as g

    from graft_core.families.wan import inspect as wi
    from graft_core.families.wan.scail import masks, nodes

    problems = []
    person = torch.zeros(5, 32, 32)
    person[:, 8:24, 8:24] = 1.0
    for shows, inside, outside in ((True, 3, 0), (False, 3, None)):  # channel order: white, red, green, blue, ...
        seven = masks.latent(masks.from_mask(person, shows=shows))[:7, -1]  # the last latent frame's first picture
        if not bool((seven[inside, 1:3, 1:3] == 1).all()) or float(seven[:, 1:3, 1:3].sum()) != 4:
            problems.append(f"SCAIL-2 mask (background shows: {shows}): the person is not blue alone")
        corner = seven[:, 0, 0]
        if float(corner.sum()) != (0 if outside is None else 1) or (outside is not None and float(corner[outside]) != 1):
            problems.append(f"SCAIL-2 mask (background shows: {shows}): wrong background, channels {corner.tolist()}")

    alone = masks.cut_out(torch.ones(32, 32, 3), masks.from_mask(person[0], shows=False))
    if float(alone.sum()) != float(person[0].sum()) * 3 or float(alone[0, 0].sum()) != 0:
        problems.append("SCAIL-2 replace leaves the reference picture's background in")
    picture = g.ImageValue(torch.zeros(5, 32, 32, 3))
    try:
        nodes.scail_animate(SimpleNamespace(device=None), positive=None, negative=None, vae=SimpleNamespace(arch="wan21"),
                            reference_image=picture, pose_video=picture, clip_vision=None, replace=True, width=64, height=64, length=5,
                            batch=1, character_mask=g.MaskValue(person[:1]))
        problems.append("SCAIL-2 replace without the person to replace is accepted")
    except g.UserError as err:
        if "driving_person" not in str(err):
            problems.append(f"SCAIL-2 replace without the person to replace: {err}")

    layers = {f"blocks.{i}.self_attn.{n}": {"format": "mxfp8" if n == "o" else "nvfp4"} for i in range(2) for n in "qko"}
    facts = {"patch_embedding.weight": ("BF16", (64, 16, 1, 2, 2)), "head.modulation": ("BF16", (1, 2, 64)), "head.head.weight": ("BF16", (64, 64)),
             "time_projection.1.weight": ("BF16", (384, 64)), "text_embedding.0.weight": ("BF16", (64, 4096)),
             "time_embedding.0.weight": ("BF16", (64, 256)), "blocks.0.ffn.0.weight": ("U8", (128, 64)),
             "blocks.0.cross_attn.k.weight": ("U8", (64, 64)), "blocks.1.cross_attn.k.weight": ("U8", (64, 64))}
    header = {k: SimpleNamespace(dtype=d, shape=s) for k, (d, s) in facts.items()}
    info = wi.detect(header, meta={"_quantization_metadata": json.dumps({"layers": layers})})
    if (info.storage, info.quant) != ("nvfp4/mxfp8", "mix"):
        problems.append(f"a mixed nvfp4 / mxfp8 file is named {info.storage} ({info.quant})")

    from graft_core.families.wan.family import _activation

    from graft_core.sampling.run import call_workspace

    shape = (1, 16, 9, 88, 88)  # 704x704, 33 frames: 9 latent frames, 1 of the reference, 2.25 of the driving video
    plain, scail = (_activation(shape, 2, {"dim": 5120, "ffn_dim": 13824, "model_type": t}) for t in ("i2v", "scail2"))
    if scail * 9 != plain * 12.25:
        problems.append(f"SCAIL-2 plans {scail / plain:.3f}x the memory of a plain Wan call, its tokens are {12.25 / 9:.3f}x")

    # 81 frames at 896x512 need more than the quarter of a 24 GB card that is kept free anyway: idle models have to leave
    card, network = 25_268_781_056, 11_023_000_000
    handle = SimpleNamespace(descriptor={"dim": 5120, "ffn_dim": 13824, "model_type": "scail2"})
    for size, long, room in (((1, 16, 21, 64, 112), True, card), ((1, 16, 9, 64, 112), False, card), ((1, 16, 21, 64, 112), False, network)):
        models = SimpleNamespace(materialize=lambda h: None, fits=lambda want, *e, room=room: network + want <= room)
        got = call_workspace(SimpleNamespace(models=models), SimpleNamespace(activation=_activation), size, handle, [], "cpu", total=card)
        if bool(got) != long:
            problems.append(f"a SCAIL-2 call of {size} with {room} bytes asks for {got} bytes beside the network")
    return problems
