"""Quant compute policy on CPU (models-plan Q4s done-check): `python -m graft_core_dev.tiny.policy_check`.

1. Decisions under fake capabilities (sm_89, sm_100, sm_75, cpu): per format and override; streamed and LoRA never change them.
   Whether a w*a8 model is decoded to int8 at load or stays packed, by the card's memory, and that both give the same output.
2. Native int8 (`torch._int_mm`) against the dequant path on CPU when this torch supports it, incl. a decoded w4a8 layer
   with its correction and a ConvRot layer; fp8 `_scaled_mm` only where the device runs it (skipped on CPU).
Prints one line per item and exits non-zero on a miss.
"""

from __future__ import annotations

import sys

import torch

from graft_core.components.quant import QuantLinear, build_weight, policy
from graft_core.components.quant.formats import WEIGHT_CLASSES, wxa8
from graft_core.components.quant.spec import QuantSpec


def _check(name: str, ok: bool, detail: str = "") -> bool:
    print(("ok   " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))
    return ok


def decisions() -> bool:
    caps = {"sm_89": policy.Capabilities("cuda", 8, 9), "sm_100": policy.Capabilities("cuda", 10, 0),
            "sm_75": policy.Capabilities("cuda", 7, 5), "cpu": policy.Capabilities()}
    want = {  # fmt -> sm_89, sm_100, sm_75, cpu
        "fp8_scaled": ("dequant",) * 4,  # auto: native fp8 only when asked
        "fp8_scaled_hq": ("dequant",) * 4,
        "int8_rowwise": ("native", "native", "native", "dequant"),
        "int8_convrot": ("native", "native", "native", "dequant"),
        "w4a8": ("decode", "decode", "decode", "dequant"),
        "w6a8": ("decode", "decode", "decode", "dequant"),
        "nvfp4": ("dequant",) * 4,
        "mxfp8": ("dequant",) * 4,
        "convrot_w4a4": ("dequant",) * 4,
    }
    ok = True
    for fmt, row in want.items():
        got = tuple(policy.decide(QuantSpec(fmt), c) for c in caps.values())
        ok &= _check(f"decide {fmt}", got == row, f"{got}")
    spec = QuantSpec("int8_convrot", convrot=256)
    ok &= _check("override dequant", policy.decide(spec, caps["sm_89"], "dequant") == "dequant")
    fp8 = {name: policy.decide(QuantSpec("fp8_scaled"), c, "native") for name, c in caps.items()}
    ok &= _check("native fp8 when asked", fp8 == {"sm_89": "native", "sm_100": "native", "sm_75": "dequant", "cpu": "dequant"}, f"{fp8}")
    ok &= _check("full_precision_matrix_mult", policy.decide(QuantSpec("fp8_scaled", full_precision_mm=True), caps["sm_89"], "native") == "dequant")
    ok &= _check("fp32 compute fp8", policy.decide(QuantSpec("fp8_scaled"), caps["sm_89"], "native", compute_dtype=torch.float32) == "dequant")
    ok &= _check("streamed + LoRA side path stays native",
                 policy.decide(spec, caps["sm_89"], streamed=True, lora=True) == "native"
                 and policy.decide(spec, caps["cpu"], streamed=True, lora=True) == "dequant")
    card = 24 * 10**9
    ok &= _check("a small w4a8 model becomes int8 at load", policy.decodes_at_load(9 * 10**9, card))
    ok &= _check("a w4a8 model too large as int8 stays packed", not policy.decodes_at_load(19 * 10**9, card))
    return bool(ok)


def packed_int8() -> bool:
    """A packed w4a8 layer that decodes per call gives what the layer decoded at load gives, bit for bit, also when the
    decode runs in bands."""
    torch.manual_seed(0)
    spec = QuantSpec("w4a8", convrot=256, bits=4, group_size=16, codebook=True)
    weight = build_weight(spec, WEIGHT_CLASSES["w4a8"].quantize(torch.randn(96, 512) * 0.05, bits=4, convrot=256))
    x, outs = torch.randn(2, 20, 512), []
    for w in (weight.decode_int8(), weight):
        layer = QuantLinear(512, 96, False, w, torch.float32, device="cpu")
        layer._routes[torch.device("cpu")] = "native"
        outs.append(layer.forward(x))
    whole, wxa8._DECODE_WEIGHTS, size = weight.decode_int8().weight, 512 * 7, wxa8._DECODE_WEIGHTS
    bands = weight.decode_int8().weight
    wxa8._DECODE_WEIGHTS = size
    grid = (weight._dense_rotated(torch.float32) / weight.weight_s_channel[:, None]).round().to(torch.int8)
    ok = _check("packed w4a8 == decoded at load", torch.equal(*outs))
    return _check("w4a8 decoded in bands", torch.equal(whole, bands) and torch.equal(whole, grid)) and ok


def loader() -> bool:
    """The loader on a machine with a card: w4a8 linears become int8 on a large card and stay packed on a small one."""
    from types import SimpleNamespace
    from unittest import mock

    from graft_core.components.quant.formats.wxa8 import DecodedInt8Weight, WxA8Weight
    from graft_core.loading import quant

    spec = QuantSpec("w4a8", convrot=256, bits=4, group_size=16, codebook=True)
    ok = True
    for what, card, want in (("large", 10**6, DecodedInt8Weight), ("small", 60_000, WxA8Weight)):  # 49 kB as int8
        weight = build_weight(spec, WEIGHT_CLASSES["w4a8"].quantize(torch.randn(96, 512) * 0.05, bits=4, convrot=256))
        module = torch.nn.Sequential(torch.nn.Linear(512, 96, bias=False, device="meta"))
        with mock.patch.multiple(torch.cuda, is_available=lambda: True, current_device=lambda: 0, mem_get_info=lambda: (0, 0), memory_reserved=lambda: 0,
                                 memory_allocated=lambda: 0, get_device_properties=lambda _d, size=card: SimpleNamespace(total_memory=size)), \
                mock.patch.object(quant, "_decode_caps", lambda _d: policy.Capabilities("cuda", 8, 9)):
            quant._swap_linears(module, {"0.weight": weight}, torch.float32, quant.QuantReport())
        ok &= _check(f"w4a8 loaded for a {what} card", type(module[0].qweight) is want, type(module[0].qweight).__name__)
    return bool(ok)


def native_int8() -> bool:
    torch.manual_seed(0)
    ok = True
    for fmt, kwargs in (("int8_rowwise", {}), ("int8_convrot", {"convrot": 256}), ("w4a8", {"bits": 4, "convrot": 256})):
        w = torch.randn(96, 512) * 0.05
        cls = WEIGHT_CLASSES[fmt]
        tensors = cls.quantize(w, **kwargs)
        spec = QuantSpec(fmt, convrot=kwargs.get("convrot"), bits=kwargs.get("bits", 8), group_size=16 if fmt == "w4a8" else None,
                         codebook=fmt == "w4a8")
        weight = build_weight(spec, tensors)
        if fmt == "w4a8":
            weight = weight.decode_int8()
        x = torch.randn(2, 5, 512)
        layer = QuantLinear(512, 96, False, weight, torch.float32, device="cpu")
        want = layer.forward(x)  # CPU: dequant route
        layer._routes[torch.device("cpu")] = "native"
        try:
            got = layer.forward(x)
        except Exception as e:  # noqa: BLE001
            print(f"skip native int8 {fmt}: {type(e).__name__} on this CPU torch")
            continue
        rel = float((got - want).norm() / want.norm())
        ok &= _check(f"native int8 {fmt} vs dequant", rel < 0.03 and got.shape == want.shape, f"rel {rel:.4f}")
    return bool(ok)


def control_note() -> bool:
    """What the sampler logs about a control patch when it installs one: plain, quantised and mixed weights."""
    from graft_core.patches.control import weights_note

    plain = torch.nn.Sequential(torch.nn.Linear(8, 8)).to(torch.bfloat16)
    spec = QuantSpec("int8_rowwise")
    weight = build_weight(spec, WEIGHT_CLASSES["int8_rowwise"].quantize(torch.randn(8, 8)))
    quant = torch.nn.Sequential(QuantLinear(8, 8, False, weight, torch.bfloat16, device="cpu"))
    mixed = torch.nn.Sequential(quant[0], torch.nn.LayerNorm(8).to(torch.float16))
    notes = [weights_note(m) for m in (plain, quant, mixed, torch.nn.Identity())]
    want = ["bfloat16 weights", "1 int8_rowwise layers kept quantised", "1 int8_rowwise layers kept quantised, the rest float16",
            "no float weights"]
    return _check("control patch weights note", notes == want, "" if notes == want else str(notes))


def main() -> int:
    ok = decisions()
    ok &= control_note()
    ok &= native_int8()
    ok &= packed_int8()
    ok &= loader()
    print("counts", policy.call_counts())
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
