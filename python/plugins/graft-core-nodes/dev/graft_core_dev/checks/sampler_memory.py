"""How the sampler plans its memory: a network that fits beside its own activations is placed whole, one that does not is
streamed from the start (not after running out of memory)."""

from __future__ import annotations

from types import SimpleNamespace

GB = 10**9


def run(family, ctx) -> list[str]:
    if family.NAME != "wan_mh":
        return []
    import torch
    from graft_worker.models import ModelManager, SimulatedBackend

    import graft_core.families.wan.animate.family  # noqa: F401  (registers its estimate)
    import graft_core.families.wan.s2v.family  # noqa: F401  (registers its estimate)
    from graft_core.family.registry import find_family
    from graft_core.loading.memory import call_workspace

    problems = []
    for name, arch, model, shape, level in (
            ("HuMo 17B, 97 frames", "wan21", 17.06, (1, 16, 26, 60, 104), "sequential_offload"),
            ("a 14B fp8 model, 81 frames", "wan21", 16.4, (1, 16, 21, 60, 104), "gpu"),
            ("HuMo 1.7B, 97 frames", "wan21", 3.48, (1, 16, 26, 60, 104), "gpu"),
            ("S2V, 80 frames", "wan21.s2v", 16.39, (1, 16, 20, 60, 104), "sequential_offload"),
            ("S2V, 48 frames", "wan21.s2v", 16.39, (1, 16, 12, 60, 104), "gpu")):
        manager = ModelManager(torch, backend=SimulatedBackend(24 * GB))
        entry = manager.get("net", load=lambda: torch.nn.Identity(), bytes_hint=int(model * GB))
        need = int(find_family(arch).activation(shape, 1, {"dim": 5120, "ffn_dim": 13824}))
        got = manager._level((entry,), None, call_workspace(SimpleNamespace(models=manager), (entry,), need))
        if got != level:
            problems.append(f"{name}: {model} GB with {need / GB:.1f} GB of activations on a 24 GB card runs in {got}, not {level}")

    # Animate with its relight LoRA, 77 frames at 832x480: planned with 5.8 GB, the allocator ran out 1485 times in 20 steps with
    # 8.4 GB left to the call
    from graft_core.sampling.run import call_bytes

    spec, shape = find_family("wan21.animate"), (1, 16, 21, 60, 104)
    net = {"dim": 5120, "ffn_dim": 13824}
    plain, lora = call_bytes(spec, shape, net), call_bytes(spec, shape, {**net, "patches": [{"key": "relight", "strength": 1.0}]})
    if not lora > plain or lora + 2.4 * GB < 11 * GB:
        problems.append(f"Animate with a LoRA is planned with {lora / GB:.1f} GB, without one with {plain / GB:.1f}")
    return problems
