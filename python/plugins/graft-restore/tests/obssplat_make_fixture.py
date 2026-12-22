"""Writes tests/data/obssplat_release_tiny.json from the release's own code (latrixlabs/obs-splat at the revision SOURCE.md names,
its pure-PyTorch path on the CPU) on the tiny model of obssplat_tiny.py. Not a test; run by hand when the fixture must be made again:

    OBSSPLAT_BACKEND=pytorch python -I tests/obssplat_make_fixture.py <obs-splat checkout> tests/data/obssplat_release_tiny.json
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(source: Path, target: Path) -> None:
    sys.path[:0] = [str(HERE), str(source)]
    package = types.ModuleType("obssplat")  # the package without its __init__ (which imports the training and data tools)
    package.__path__ = [str(source / "obssplat")]
    sys.modules["obssplat"] = package
    import torch

    import obssplat_tiny as tiny
    from obssplat.models.config import ObsSplatConfig
    from obssplat.models.obssplat import ObsSplat

    torch.manual_seed(0)
    model = ObsSplat(ObsSplatConfig(**tiny.CONFIG)).eval()
    weights = tiny.state(model)
    model.load_state_dict(weights)
    frames, exposure = tiny.clip(*tiny.CLIP), tiny.exposure(tiny.CLIP[0])
    out: dict[str, torch.Tensor] = {**tiny.summary("input", frames), "exposure": exposure}
    with torch.no_grad():
        state = model.encode(frames, exposure=exposure)
        out.update(tiny.summary("flows.fwd", state.flows.fwd[0]))
        out.update(tiny.summary("flows.bwd", state.flows.bwd[0]))
        out.update(tiny.summary("feats", state.feats[0].float()))
        for name, (interval, tau, scale) in tiny.TARGETS.items():
            out.update(tiny.summary(f"render.{name}", model.render(state, torch.tensor(interval), torch.tensor(tau), scale=scale).float()))
        unknown = model.encode(frames)
        out.update(tiny.summary("render.unknown", model.render(unknown, torch.tensor([1]), torch.tensor([0.5])).float()))
        long = tiny.clip(tiny.LONG, *tiny.CLIP[1:], seed=5)[0]
        out.update(tiny.summary("video", torch.cat(list(model.video(long, 4, 2)))))
    tensors = {k: {"shape": list(v.shape), "data": [float(f"{x:.9g}") for x in v.flatten().tolist()]} for k, v in sorted(out.items())}
    meta = {"config": json.dumps(tiny.CONFIG), "layout": tiny.layout(model), "tensors": str(len(weights)), "source": "latrixlabs/obs-splat pure-PyTorch path, CPU"}
    target.write_text(json.dumps({"meta": meta, "tensors": tensors}, separators=(",", ":")) + "\n", encoding="utf-8")
    print(target, {k: tuple(v.shape) for k, v in out.items()})


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
