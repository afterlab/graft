"""The float32 regions of the Wan reference (timestep path, head, modulation and norms) stay float32 in Graft, whatever
dtype the file stores and whatever dtype the blocks compute in: a rounded timestep vector shifts every token."""

from __future__ import annotations


def run(family, ctx) -> list[str]:
    if family.NAME != "wan":
        return []
    import torch

    from graft_core.components.quant import load_quantized
    from graft_core.families.wan.network import FLOAT32, STORED, WanConfig, WanModel, float32_regions
    from graft_core.loading.meta import empty_module

    problems: list[str] = []
    cfg = WanConfig(dim=96, ffn_dim=128, num_layers=1, num_heads=4, text_dim=32, freq_dim=32)
    torch.manual_seed(0)
    exact = WanModel(cfg).float().eval().requires_grad_(False)
    exact.compute_dtype = torch.float32
    x, ctx_, t = torch.randn(1, 16, 2, 8, 8), torch.randn(1, 12, 32), torch.tensor([937.0])

    def vectors(model):
        seen = {}
        hooks = [model.get_submodule(n).register_forward_hook(lambda m, a, out, n=n: seen.__setitem__(n, (a[0].dtype, out)))
                 for n in FLOAT32]
        out = model(x, t, ctx_)
        for h in hooks:
            h.remove()
        return seen, out

    want, _ = vectors(exact)
    for stored in (torch.float32, torch.bfloat16):
        state = {k: (v.to(torch.float8_e4m3fn) if k.startswith("blocks.") and k.endswith(("q.weight", "k.weight", "v.weight", "o.weight"))
                     and "norm" not in k else v.to(stored)) for k, v in exact.state_dict().items()}
        model = empty_module(lambda: WanModel(cfg))
        load_quantized(model, state, device="cpu", compute_dtype=torch.bfloat16, stored=STORED)
        float32_regions(model)
        model.compute_dtype = torch.bfloat16
        got, _ = vectors(model.eval().requires_grad_(False))
        for name in FLOAT32:
            if got[name][0] is not torch.float32 or got[name][1].dtype is not torch.float32:
                problems.append(f"{name} ({stored}): runs in {got[name][0]}, not float32")
        for name in FLOAT32[:3]:  # the head's input has been through the bf16 blocks
            if stored is torch.float32 and not torch.equal(got[name][1], want[name][1]):
                problems.append(f"{name}: the timestep path of a float32 file is not exact")
        if stored is torch.float32 and model.blocks[0].modulation.dtype is not torch.float32:
            problems.append("the loader rounds a float32 modulation")
    return problems
