"""CPU check of the sampler hooks (alpha.4 X1 and PS, alpha.5 TV): `python -m graft_core_dev.tiny.sampler_hooks_check`.

1. Detail daemon: at a step inside the window the network gets the input scaled for the lower sigma and its time, and
   the prediction it returns is re-expressed so the sampler's x0 (read at the real sigma) equals the x0 the network meant
   at the sigma it was told; the adjustment is the curve times the family's scale; outside the window the call is the
   plain one. Checked on an eps and a v discrete schedule and on a flow schedule.
2. Variation seed: the variation noise's weight in the blend equals the strength, the blend keeps unit variance,
   strength 0 and 1 give the two noises exactly.
3. Previews: the preview of a joint video and audio latent reaches the family's tiny video decoder (a small random one
   here), not the linear map.
Exits non-zero on a failed item.
"""

from __future__ import annotations

import sys
from types import SimpleNamespace

import torch

from graft_core.sampling.ext.schedule.variation import slerp
from graft_core.sampling.ext.sigmas.nodes import DetailDaemonHook, detail_scale
from graft_core.sampling.ext.sigmas import tools
from graft_core.sampling.model_sampling import DiscreteSchedule, FlowSchedule


def _daemon(ms, sigmas: torch.Tensor, arch: str, kind: str, amount: float) -> list[str]:
    found = []
    info = SimpleNamespace(ms=ms, sigmas=sigmas, arch=arch, kind=kind)
    params = {"detail_amount": amount, "start": 0.2, "end": 0.8, "bias": 0.5}
    hook = DetailDaemonHook(info, params)
    curve = tools.detail_curve(len(sigmas) - 1, **params) * detail_scale(arch, kind)
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 4, 8, 8, generator=g, dtype=torch.float64) * 3.0
    raw = torch.randn(2, 4, 8, 8, generator=g, dtype=torch.float64)
    for i in range(len(sigmas) - 1):
        sigma = sigmas[i].double()
        seen = {}

        def network(x_in, t, s, rows, extra):
            seen.update(x_in=x_in, t=t)
            return raw

        c_in = ms.c_in(sigma)
        t = ms.model_time(sigma).double()
        pred = hook.model_call(network, x * c_in, t, sigma, [None], None)
        a = float(curve[i])
        if a == 0.0:
            if pred is not raw or not torch.equal(seen["x_in"], x * c_in):
                found.append(f"{kind}/{arch} step {i}: outside the window the call is not the plain one")
            continue
        told = sigma * (1.0 - a)
        if not torch.allclose(seen["x_in"], x * ms.c_in(told), rtol=1e-5, atol=1e-6):
            found.append(f"{kind}/{arch} step {i}: input not scaled for sigma {float(told):.4g}")
        if abs(float(seen["t"]) - float(ms.model_time(told))) > 1e-4 * max(1.0, abs(float(seen["t"]))):
            found.append(f"{kind}/{arch} step {i}: time {float(seen['t']):.5g}, expected {float(ms.model_time(told)):.5g}")
        want = ms.to_x0(raw, x, told)
        got = ms.to_x0(pred.double(), x, sigma)
        if not torch.allclose(got, want, rtol=1e-4, atol=1e-5):
            found.append(f"{kind}/{arch} step {i}: x0 differs from the x0 at the told sigma by {float((got - want).abs().max()):.3g}")
    if float(curve.max()) <= 0.0 or abs(float(curve.max()) - amount * detail_scale(arch, kind)) > 1e-6:
        found.append(f"{kind}/{arch}: curve peak {float(curve.max()):.4g}, expected {amount * detail_scale(arch, kind):.4g}")
    return found


def daemon_problems() -> list[str]:
    karras = torch.cat([torch.linspace(14.6 ** (1 / 7), 0.03 ** (1 / 7), 30) ** 7, torch.zeros(1)]).float()
    flow = torch.cat([torch.linspace(1.0, 0.05, 9), torch.zeros(1)]).float()
    return (_daemon(DiscreteSchedule(prediction="eps"), karras, "sdxl", "discrete", 0.3)
            + _daemon(DiscreteSchedule(prediction="v"), karras, "sd15", "discrete", 0.3)
            + _daemon(FlowSchedule(None), flow, "zimage", "flow", 0.3))


def variation_problems() -> list[str]:
    found = []
    g = torch.Generator().manual_seed(1)
    a, b = torch.randn(2, 4, 64, 64, generator=g), torch.randn(2, 4, 64, 64, generator=g)
    for s in (0.05, 0.15, 0.3, 0.7):
        out = slerp(a, b, s, share=True)
        for i in range(2):
            basis = torch.stack([a[i].flatten(), b[i].flatten()], 1).double()
            w = torch.linalg.lstsq(basis, out[i].flatten().double()[:, None]).solution.flatten()
            if abs(float(w[1]) - s) > 2e-3:
                found.append(f"variation weight {float(w[1]):.4f} at strength {s}")
        if abs(float(out.std()) - float(a.std())) > 0.02:
            found.append(f"variation blend std {float(out.std()):.3f} at strength {s}")
    if not torch.equal(slerp(a, b, 0.0, share=True), a) or not torch.equal(slerp(a, b, 1.0, share=True), b):
        found.append("strength 0 or 1 does not give the base or the variation noise")
    return found


def preview_problems() -> list[str]:
    import os
    import tempfile
    from pathlib import Path

    from graft_worker import preview, taehv
    from safetensors.torch import save_file

    from graft_core.sampling.state import _preview

    torch.manual_seed(2)
    net = taehv._build(torch, [8, 8, 8, 8], 24, [1, 2, 2], 2, taehv.SPACE_UP)
    x0 = {"video": torch.randn(1, 24, 7, 4, 6), "audio": torch.randn(1, 64, 37)}
    before = os.environ.get("GRAFT_MODEL_DIRS")
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "vae_approx").mkdir()
        save_file(net.state_dict(), Path(tmp) / "vae_approx" / "taeh3.safetensors")
        os.environ["GRAFT_MODEL_DIRS"] = tmp
        preview.configure("taesd")
        try:
            w, h, rgb = preview.latent_rgb(_preview(x0, "video"), "h3", 640)
        finally:
            preview.configure("latent_rgb")
            if before is None:
                del os.environ["GRAFT_MODEL_DIRS"]
            else:
                os.environ["GRAFT_MODEL_DIRS"] = before
    if not torch.equal(_preview(x0, "video"), x0["video"][:, :, :1]):
        return ["the preview is not the first latent frame"]
    if (w, h) != (6 * 16, 4 * 16) or len(rgb) != 3 * w * h:
        return [f"the preview of a 6x4 video latent is {w}x{h}: the tiny video decoder was not used"]
    return []


if __name__ == "__main__":
    bad = daemon_problems() + variation_problems() + preview_problems()
    for line in bad:
        print("FAIL", line)
    print("ok" if not bad else f"{len(bad)} problem(s)")
    sys.exit(1 if bad else 0)
