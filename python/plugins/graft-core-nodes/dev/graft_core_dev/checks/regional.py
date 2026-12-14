"""Cross-family check of regional conditioning (X2), on the CPU.

Toy cases (the extension driven like the sampler: `model_call` for the rows of a call, `entry_weights` + `guidance.combine`
per side): a background entry fills what a mask leaves and keeps `SCENE_SHARE` under it; two half masks with the same prediction equal
it; a zero-strength region changes nothing; area entries run on the cropped latent (rows of one crop share a call, batch
items sliced right, pasted back, weight 0 outside and feathered at inner edges); crops align to the family's multiple; mask
bounds crop to the mask's bounding box; 5-D latents (masks per frame, crops over every frame); masks and fraction areas cut to
a sampler region; per-token model time and a network that refuses a crop run uncropped; the SDK fields survive a copy and a
worker transfer.

Per family: the first chain with a Sampler runs again with its positive conditioning made regional: an all-ones mask equals
the plain run bit for bit; two half masks of the same prompt equal it within tolerance; a zero-strength region beside the plain
entry equals it within tolerance; an area entry (left half) beside the plain entry runs and is finite.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import graft as g
import torch
from graft_core.sampling import extensions
from graft_core.sampling.ext.regional import composite
from graft_core.sampling.guidance import combine
from graft_core_dev.tiny import chain

TOL = 2e-3  # relative, for runs whose rows are batched differently


def _info(arch: str = "sdxl", region=None):
    return SimpleNamespace(arch=arch, region=region, ctx=SimpleNamespace(log=None))


def _entry(value: float = 0.0, **fields) -> g.CondEntry:
    e = g.CondEntry(cross_attn=torch.full((1, 3, 4), float(value)), pooled=None, extras={})
    for k, v in fields.items():
        setattr(e, k, v)
    return e


def _half(h: int, w: int, left: bool) -> torch.Tensor:
    m = torch.zeros((1, h, w))
    if left:
        m[..., : w // 2] = 1.0
    else:
        m[..., w // 2 :] = 1.0
    return m


class Net:
    """Toy network: output = tanh(x) + the row's token mean; records every call's input shape."""

    def __init__(self, refuse_crops: bool = False):
        self.shapes: list[tuple] = []
        self.refuse = refuse_crops

    def __call__(self, x, t, sigma, rows, extra):
        self.shapes.append(tuple(x.shape))
        if self.refuse and tuple(x.shape[-2:]) != self.full:
            raise RuntimeError("Sizes of tensors must match (toy spatial input)")
        b = x.shape[0] // len(rows)
        bias = torch.cat([torch.full((b, *x.shape[1:]), float(r.cross_attn.mean())) for r in rows])
        return torch.tanh(x) + bias


def toy_problems() -> list[str]:
    p: list[str] = []
    h = w = 16
    like = torch.zeros((1, 4, h, w))
    reg = composite.Regional(_info(), [])
    bg, left = _entry(1.0), _entry(2.0, mask=_half(64, 64, True))
    ws = reg.entry_weights([bg, left], like, None)
    total, share = sum(ws), composite.SCENE_SHARE
    if not (torch.allclose(total[..., : w // 2], torch.full_like(total[..., : w // 2], 1 + share))
            and torch.allclose(total[..., w // 2 :], torch.ones_like(total[..., w // 2 :]))):
        p.append("weights: background + mask are not 1 + the scene share under the mask and 1 outside it")
    if (abs(float(ws[0][..., : w // 2].max()) - share) > 1e-6 or abs(float(ws[0][..., : w // 2].min()) - share) > 1e-6
            or float(ws[0][..., w // 2 :].min()) < 1 - 1e-6):
        p.append("weights: the background does not keep the scene share under the mask and fill what the mask leaves")
    if reg.entry_weights([bg, _entry(3.0)], like, None) is not None:
        p.append("weights: a side without regional entries is not left alone")
    pred = torch.randn((1, 4, h, w), generator=torch.Generator().manual_seed(1))
    a, b2 = _entry(1.0, mask=_half(64, 64, True)), _entry(1.0, mask=_half(64, 64, False))
    out = combine([pred, pred], [a, b2], reg.entry_weights([a, b2], like, None))
    if not torch.allclose(out, pred, atol=1e-6):
        p.append("two half masks of one prediction do not equal it")
    zero = _entry(5.0, mask=_half(64, 64, True), mask_strength=0.0)
    other = torch.randn((1, 4, h, w), generator=torch.Generator().manual_seed(2))
    if not torch.equal(combine([pred, other], [bg, zero], reg.entry_weights([bg, zero], like, None)), pred):
        p.append("a zero-strength region changed the background's prediction")
    # holes: two masks covering only the left half, no background
    l1, l2 = _entry(1.0, mask=_half(64, 64, True)), _entry(2.0, mask=_half(64, 64, True))
    if not torch.isfinite(combine([pred, other], [l1, l2], reg.entry_weights([l1, l2], like, None))).all():
        p.append("holes: non-finite composite")

    # area crops: rows of one crop share a call, b = 2 items per row
    net = Net()
    x_in = torch.randn((6, 4, h, w), generator=torch.Generator().manual_seed(3))
    area = _entry(4.0, area=(0.0, 0.0, 0.5, 0.5), area_unit="fraction")
    area2 = g.CondEntry(cross_attn=torch.full((1, 3, 4), 6.0), extras=copy.deepcopy(area.extras))
    rows = [bg, area, area2]
    out = reg.model_call(net, x_in, torch.zeros(6), torch.tensor(1.0), rows, None)
    if sorted(net.shapes) != sorted([(2, 4, h, w), (2, 4, 8, 8), (2, 4, 8, 8)]) and sorted(net.shapes) != sorted([(2, 4, h, w), (4, 4, 8, 8)]):
        p.append(f"area: unexpected network calls {net.shapes}")
    want = torch.tanh(x_in[2:4, :, :8, :8]) + 4.0
    if not torch.allclose(out[2:4, :, :8, :8], want) or float(out[2:4, :, 8:, :].abs().max()) != 0.0:
        p.append("area: the crop is not pasted back alone")
    if not torch.allclose(out[0:2], torch.tanh(x_in[0:2]) + 1.0):
        p.append("area: the full row changed")
    if not torch.allclose(out[4:6, :, :8, :8], torch.tanh(x_in[4:6, :, :8, :8]) + 6.0):
        p.append("area: batch items of the second row are sliced wrong")
    wa = reg.region_weight(area, like)
    if float(wa[..., 8:, :].abs().max()) != 0.0 or float(wa[..., 0, 0]) != 1.0 or not 0.0 < float(wa[..., 7, 7]) < 1.0:
        p.append("area: weight not 0 outside, 1 at the border corner and feathered at the inner edge")
    regional_only = combine([out[2:4]], [area], None)
    if regional_only.shape != (2, 4, h, w):
        p.append("area: wrong composite shape")
    # alignment to the family multiple (zimage: 16 px / 8 = 2 cells)
    zreg = composite.Regional(_info("zimage"), [])
    odd = _entry(1.0, area=(1.0, 1.0, 3.0, 3.0))
    if zreg.multiple > 1:
        c = zreg.crop(odd, (1, 16, h, w))
        if c is None or any(v % zreg.multiple for v in c):
            p.append(f"area: crop {c} not aligned to {zreg.multiple} cells")
    # mask bounds
    mb = torch.zeros((1, 64, 64))
    mb[:, 16:32, 32:48] = 1.0
    bounded = _entry(1.0, mask=mb, set_cond_area="mask_bounds")
    if reg.crop(bounded, (1, 4, h, w)) != (4, 8, 8, 12):
        p.append(f"mask bounds: crop {reg.crop(bounded, (1, 4, h, w))} is not the mask's bounding box (4, 8, 8, 12)")
    # 5-D: per-frame masks and crops over every frame
    like5 = torch.zeros((1, 4, 3, h, w))
    frames = torch.zeros((3, 64, 64))
    frames[0, :, :32] = 1.0
    frames[1:, :, 32:] = 1.0
    w5 = reg.region_weight(_entry(1.0, mask=frames), like5)
    if tuple(w5.shape[-3:]) != (3, h, w) or float(w5[0, 0, 0, 0, 0]) < 0.99 or float(w5[0, 0, 0, 0, -1]) > 0.01:
        p.append(f"5-D: per-frame mask weight wrong (shape {tuple(w5.shape)})")
    net5 = Net()
    x5 = torch.randn((1, 4, 3, h, w))
    out5 = reg.model_call(net5, x5, torch.zeros(1), torch.tensor(1.0), [area], None)
    if net5.shapes != [(1, 4, 3, 8, 8)] or float(out5[..., 8:, :].abs().max()) != 0.0:
        p.append(f"5-D: area crop wrong ({net5.shapes})")
    # sampler region: the right half of a 256 px frame; the frame's right-half area covers the whole tile, a left-half mask nothing
    tile = composite.Regional(_info(region=extensions.Region(128, 0, 128, 128, 256, 128)), [])
    right = _entry(1.0, area=(0.5, 0.0, 0.5, 1.0), area_unit="fraction")
    if tile.crop(right, (1, 4, h, w)) is not None:
        p.append("region: a frame area over the whole tile still crops")
    wt = tile.region_weight(_entry(1.0, mask=torch.cat([_half(64, 128, True)], 0)), like)
    if float(wt.max()) > 1e-6:
        p.append("region: a left-half frame mask weighs on the right-half tile")
    # per-token time and refusing networks run uncropped
    net_t = Net()
    reg.model_call(net_t, x_in[:2], torch.zeros((2, 64)), torch.tensor(1.0), [area], None)
    if net_t.shapes != [(2, 4, h, w)]:
        p.append("per-token time: the call was cropped")
    refuse = composite.Regional(_info(), [])
    net_r = Net(refuse_crops=True)
    net_r.full = (h, w)
    out_r = refuse.model_call(net_r, x_in[:2], torch.zeros(2), torch.tensor(1.0), [area], None)
    if not refuse.no_crop or tuple(out_r.shape) != (2, 4, h, w) or refuse.crop(area, (1, 4, h, w)) is not None:
        p.append("refused crop: no uncropped fallback")
    # SDK fields: copy and worker transfer
    e = _entry(1.0, mask=_half(8, 8, True), mask_strength=0.5, set_cond_area="mask_bounds")
    e.area, e.area_unit = (0.1, 0.2, 0.3, 0.4), "fraction"
    try:
        from graft_worker.transfer import bundles

        tensors, meta = bundles.to_bundle(g.ConditioningValue(arch="sdxl", entries=[e]))
        back = bundles.from_bundle(tensors, meta).entries[0]
        if not (torch.equal(back.mask, e.mask) and back.area == e.area and back.area_unit == "fraction"
                and back.mask_strength == 0.5 and back.set_cond_area == "mask_bounds"):
            p.append("SDK: regional fields lost in a worker transfer")
    except ImportError:
        pass
    if composite.factory(_info(), [bg]) is not None or composite.factory(_info(), [bg, left]) is None:
        p.append("factory: built for plain entries or not for regional ones")
    return p


# ---- per family ---------------------------------------------------------------------------------------------------


def _regional(steps: list[dict], kind: str) -> list[dict] | None:
    """The chain with the first Sampler's positive conditioning made regional (`kind`)."""
    steps = copy.deepcopy(steps)
    for i, step in enumerate(steps):
        pos = step.get("inputs", {}).get("positive")
        if step["node"] != "Sampler" or not (isinstance(pos, dict) and "$from" in pos):
            continue

        def rect(name, x, w):
            return {"id": name, "node": "RectangleMask", "inputs": {"width": 64, "height": 64, "x": x, "y": 0.0, "rect_width": w,
                                                                  "rect_height": 1.0, "feather": 0}}

        def setm(name, mask, strength=1.0):
            return {"id": name, "node": "ConditioningSetMask", "inputs": {"conditioning": pos, "mask": {"$from": f"{mask}.mask"},
                                                                         "strength": strength, "set_cond_area": "default"}}

        def comb(name, *items):
            return {"id": name, "node": "ConditioningCombine", "inputs": {"items": [{"$from": f"{n}.conditioning"} for n in items]}}

        if kind == "ones":
            add, out = [rect("r_all", 0.0, 1.0), setm("c_all", "r_all")], "c_all"
        elif kind == "halves":
            add, out = [rect("r_l", 0.0, 0.5), rect("r_r", 0.5, 0.5), setm("c_l", "r_l"), setm("c_r", "r_r"), comb("c_lr", "c_l", "c_r")], "c_lr"
        elif kind == "zero":
            add = [rect("r_l", 0.0, 0.5), setm("c_z", "r_l", 0.0),
                   {"id": "c_bg", "node": "ConditioningCombine", "inputs": {"items": [pos, {"$from": "c_z.conditioning"}]}}]
            out = "c_bg"
        else:  # area
            add = [{"id": "c_a", "node": "ConditioningSetAreaPercent", "inputs": {"conditioning": pos, "x": 0.0, "y": 0.0, "width": 0.5,
                                                                                 "height": 1.0, "strength": 1.0}},
                   {"id": "c_bg", "node": "ConditioningCombine", "inputs": {"items": [pos, {"$from": "c_a.conditioning"}]}}]
            out = "c_bg"
        step["inputs"]["positive"] = {"$from": f"{out}.conditioning"}
        return [*steps[:i], *add, *steps[i:]]
    return None


def _run(host, steps: list[dict]):
    """`chain.run`, with a variadic port given as a list of `$from` (Combine conditioning)."""
    import graft_worker.run_node as rn
    from graft_worker import _protocol as wp

    plain = rn.build_input

    def build(port, value, results, type_vars):
        if isinstance(value, list) and value and all(isinstance(v, dict) and "$from" in v for v in value):
            items = [results[v["$from"]] for v in value]
            return wp.ValueDesc(ty=f"List<{items[0].ty}>", repr=wp.ValueReprList(items=items))
        return plain(port, value, results, type_vars)

    rn.build_input = build
    try:
        return chain.run(host, steps)
    finally:
        rn.build_input = plain


def _arrays(run) -> dict[str, torch.Tensor]:
    return {key: t for key, o in run.outputs.items() for _, t in chain._tensors(o.value) if t.is_floating_point()}


def _close(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and float((a.float() - b.float()).abs().max()) <= TOL * max(1.0, float(a.float().abs().max()))


def run(family, ctx) -> list[str]:
    problems = toy_problems()
    host = chain.host_for(ctx["plugin"])
    if "ConditioningSetMask" not in host.nodes:
        return problems
    chains = family.chains(ctx["files"])
    for name, base in ctx["runs"].items():
        if _regional(chains[name], "ones") is None:
            continue
        a = _arrays(base)
        for kind in ("ones", "halves", "zero", "area"):
            try:
                other = _run(host, _regional(chains[name], kind))
            except Exception as err:  # noqa: BLE001
                problems.append(f"{name} with regional {kind}: {type(err).__name__}: {err}")
                continue
            b = _arrays(other)
            if kind == "area":
                if not all(o.finite for o in other.outputs.values()):
                    problems.append(f"{name}: an area entry gave non-finite outputs")
                continue
            for key, t in a.items():
                if key not in b:
                    problems.append(f"{name}.{key}: missing with regional {kind}")
                elif kind == "ones" and not torch.equal(t, b[key]):
                    problems.append(f"{name}.{key}: an all-ones mask changed the output")
                elif kind != "ones" and not _close(t, b[key]):
                    diff = float((t.float() - b[key].float()).abs().max())
                    problems.append(f"{name}.{key}: regional {kind} differs from the plain run by {diff:.3g}")
        break  # one chain per family
    return problems
