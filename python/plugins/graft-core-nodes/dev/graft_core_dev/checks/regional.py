"""Cross-family check of regional conditioning (X2), on the CPU.

Toy cases (the extension driven like the sampler: `model_call` for the rows of a call, `entry_weights` + `guidance.combine`
per side): a background entry fills what a mask leaves and keeps `SCENE_SHARE` under it; two half masks with the same prediction equal
it; a zero-strength region changes nothing; area entries run on the cropped latent (rows of one crop share a call, batch
items sliced right, pasted back, weight 0 outside and feathered at inner edges); crops align to the family's multiple; mask
bounds crop to the mask's bounding box; attention coupling (rows of a side share the blend of their image-token attention
outputs: the toy cross-attention and joint-attention networks give every row the same picture, the mask-weighted mix of the
regions' values; a zero-strength region leaves the scene bit for bit; areas run uncropped; a side split over calls is left
to the composite; the image tokens of each token layout); 5-D latents (masks per frame, crops over every frame); masks and fraction areas cut to
a sampler region; per-token model time and a network that refuses a crop run uncropped; the SDK fields survive a copy and a
worker transfer.

Per family: the first chain with a Sampler runs again with its positive conditioning made regional: an all-ones mask equals
the plain run bit for bit; two half masks of the same prompt equal it within tolerance; a zero-strength region beside the plain
entry equals it within tolerance; an area entry (left half) beside the plain entry runs and is finite.
"""

from __future__ import annotations

import copy
import logging
from types import SimpleNamespace

import graft as g
import torch
from graft_core.sampling import extensions
from graft_core.sampling.ext.regional import composite
from graft_core.sampling.guidance import combine
from graft_core_dev.tiny import chain

TOL = 2e-3  # relative, for runs whose rows are batched differently


def _info(arch: str = "sdxl", region=None):
    return SimpleNamespace(arch=arch, region=region, ctx=SimpleNamespace(log=logging.getLogger("graft.check")))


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


class CrossNet:
    """Toy UNet-like network through the attention call site: image tokens (one per latent cell) attend to the row's own
    tokens, whose values are the row's constant; so a row's output is its tokens' value wherever it is not coupled."""

    regional_attention = "cross"

    def __call__(self, x, t, sigma, rows, extra):
        from graft_core.components.attention import attention

        n, c, h, w = x.shape
        b = n // len(rows)
        q = x.reshape(n, 1, c, h * w).transpose(-1, -2)
        kv = torch.cat([r.cross_attn.expand(b, -1, -1) for r in rows])[:, None, :, :c]
        out = attention(q, kv, kv)
        return out.transpose(-1, -2).reshape(n, c, h, w)


class JointNet:
    """Toy joint-attention network ([text, image] tokens, `text_first`, 2x2 patches)."""

    regional_attention = "text_first"
    token_patch = (1, 2, 2)

    def __call__(self, x, t, sigma, rows, extra):
        from graft_core.components.attention import attention

        n, c, h, w = x.shape
        b = n // len(rows)
        img = x.reshape(n, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(n, (h // 2) * (w // 2), c * 4)
        txt = torch.cat([r.cross_attn.expand(b, -1, -1) for r in rows])
        txt = txt.repeat(1, 1, (c * 4) // txt.shape[-1] + 1)[..., : c * 4]
        seq = torch.cat([txt, img], dim=1)[:, None]
        out = attention(seq, seq, seq)[:, 0, txt.shape[1] :]
        return out.reshape(n, h // 2, w // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(n, c, h, w)


def coupling_problems() -> list[str]:
    p: list[str] = []
    h = w = 16
    gen = torch.Generator().manual_seed(7)
    x_in = torch.randn((3, 4, h, w), generator=gen) * 0.01
    bg, left = _entry(1.0), _entry(2.0, mask=_half(64, 64, True))
    right = _entry(3.0, mask=_half(64, 64, False))
    neg = _entry(-1.0)
    reg = composite.Regional(_info(), [])
    reg.bind_sides(CrossNet(), [bg, left, right], [neg])
    if reg.style != "cross" or not reg.no_crop:
        p.append("coupling: bind_sides did not turn coupling on for a cross-attention adapter")
    net = CrossNet()
    out = reg.model_call(net, x_in, torch.zeros(3), torch.tensor(1.0), [bg, left, right], None)
    if not (torch.allclose(out[0], out[1], atol=1e-5) and torch.allclose(out[0], out[2], atol=1e-5)):
        p.append("coupling: the rows of one side do not carry the same picture")
    ws = reg.entry_weights([bg, left, right], x_in[:1], None)
    den = sum(ws)
    want = (ws[0] * 1.0 + ws[1] * 2.0 + ws[2] * 3.0) / den
    if not torch.allclose(out[:1], want.expand_as(out[:1]), atol=1e-4):
        p.append("coupling: the coupled output is not the mask-weighted mix of the regions' values")
    if float(out[0, 0, 0, 0]) <= 1.5 or float(out[0, 0, 0, -1]) <= 2.5:
        p.append("coupling: a region's cells do not read their own prompt")
    # the negative row in the same call is left alone
    x4 = torch.randn((4, 4, h, w), generator=gen) * 0.01
    out4 = reg.model_call(net, x4, torch.zeros(4), torch.tensor(1.0), [bg, left, right, neg], None)
    if not torch.allclose(out4[3], torch.full_like(out4[3], -1.0), atol=1e-5):
        p.append("coupling: the negative row changed")
    # zero strength: the scene's own output, bit for bit
    zero = _entry(5.0, mask=_half(64, 64, True), mask_strength=0.0)
    zreg = composite.Regional(_info(), [])
    zreg.bind_sides(CrossNet(), [bg, zero], None)
    zo = zreg.model_call(net, x_in[:2], torch.zeros(2), torch.tensor(1.0), [bg, zero], None)
    plain = net(x_in[:1], torch.zeros(1), torch.tensor(1.0), [bg], None)
    if not torch.equal(zo[0], plain[0]):
        p.append("coupling: a zero-strength region changed the scene's output")
    # a zero-strength row is not run: the call is the one without it
    seen: list[tuple] = []

    def rec0(x, t, sigma, rows, extra):
        seen.append(tuple(x.shape))
        return net(x, t, sigma, rows, extra)

    z0 = zreg.model_call(rec0, x_in[:2], torch.zeros(2), torch.tensor(1.0), [bg, zero], None)
    if seen != [(1, 4, h, w)] or not torch.equal(z0[0], plain[0]) or float(z0[1].abs().max()) != 0.0:
        p.append(f"zero strength: the row still runs ({seen}) or the scene changed")
    # a side split over calls is left to the composite
    sreg = composite.Regional(_info(), [])
    sreg.bind_sides(CrossNet(), [bg, left, right], None)
    so = sreg.model_call(net, x_in[:2], torch.zeros(2), torch.tensor(1.0), [bg, left], None)
    if not torch.allclose(so[1], torch.full_like(so[1], 2.0), atol=1e-5):
        p.append("coupling: a side split over calls was coupled")
    # areas run uncropped
    area = _entry(4.0, area=(0.5, 0.0, 0.5, 1.0), area_unit="fraction")
    areg = composite.Regional(_info(), [])
    areg.bind_sides(CrossNet(), [bg, area], None)
    shapes: list[tuple] = []

    def rec(x, t, sigma, rows, extra):
        shapes.append(tuple(x.shape))
        return net(x, t, sigma, rows, extra)

    ao = areg.model_call(rec, x_in[:2], torch.zeros(2), torch.tensor(1.0), [bg, area], None)
    if shapes != [(2, 4, h, w)] or not torch.allclose(ao[0], ao[1], atol=1e-5) or not float(ao[0, 0, 0, -1]) > float(ao[0, 0, 0, 0]):
        p.append(f"coupling: an area entry ran cropped or was not weighted in attention ({shapes})")
    # joint attention (text first, 2x2 patches)
    jreg = composite.Regional(_info("flux1.schnell"), [])
    jnet = JointNet()
    jreg.bind_sides(jnet, [bg, left, right], None)
    jo = jreg.model_call(jnet, x_in, torch.zeros(3), torch.tensor(1.0), [bg, left, right], None)
    if not (torch.allclose(jo[0], jo[1], atol=1e-5) and torch.allclose(jo[0], jo[2], atol=1e-5)) or not torch.isfinite(jo).all():
        p.append("coupling (joint): the rows of one side do not carry the same picture")
    unc = jnet(x_in, torch.zeros(3), torch.tensor(1.0), [bg, left, right], None)
    if torch.allclose(unc[0], unc[1], atol=1e-3):
        p.append("coupling (joint): the toy rows do not differ uncoupled (the check proves nothing)")
    # image-token layouts
    c = composite.Coupler("text_first", [], 1, (8, 8), 2, 5, rows=1)
    if c.image_part(5 + 16, 21) != (slice(5, 21), (4, 4)) or c.image_part(16, 16) is not None:
        p.append("coupling: text_first image tokens misplaced")
    c = composite.Coupler("image_first", [], 1, (8, 8), 2, 5, rows=1)
    if c.image_part(16 + 32, 48) != (slice(0, 16), (4, 4)) or c.image_part(16, 16) is not None or c.image_part(32, 32) is None:
        p.append("coupling: image_first image tokens misplaced or a caption-only call taken")
    c = composite.Coupler("cross", [], 1, (128, 128), 1, 77, rows=1)
    if c.image_part(64 * 64, 77) != (slice(0, 4096), (64, 64)) or c.image_part(4096, 4096) is not None:
        p.append("coupling: cross-attention levels misread")
    if composite.Regional(_info(), []).style is not None:
        p.append("coupling: on without an adapter")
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
    problems = toy_problems() + coupling_problems()
    host = chain.host_for(ctx["plugin"])
    if "ConditioningSetMask" not in host.nodes or getattr(family, "NO_REGIONAL", False):  # a family of sound has no picture to mask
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
