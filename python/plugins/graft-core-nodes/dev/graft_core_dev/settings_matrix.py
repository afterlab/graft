"""Every setting a node can put on a run, on every model family, on tiny random networks (CPU, minutes for all).

    python -m graft_core_dev.settings_matrix [family ...]      # prints the table

`answers(family)` runs each setting once and gives `{setting: (answer, text)}`:

- `ok`: the result is another one than without the setting;
- `speed`: the setting is about speed or memory and the result is the same (`SPEED`);
- `warned`: the result is the same, and a warning on the node says so;
- `refused`: an error that names the reason (a `g.UserError` or `g.Unsupported`);
- `unseen`: it acts, and the tiny network is too small to show it (`UNSEEN`, with the reason);
- `silent`: the result is the same and nothing says so. `tests/test_settings_matrix.py` allows none of these.

A new node that takes and returns a model or a conditioning goes into `MODEL` or `CONDITIONING` with values strong enough to show on a tiny network,
or into `ELSEWHERE` with the reason it has no row here. A new family goes into `FAMILIES`, or into `OWN_SAMPLER`.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import tempfile
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_core_dev import check_family
from graft_core_dev.tiny import chain, legacy

FAMILIES = {  # arch of the family: (harness, chain)
    "sdxl": ("sdxl", "sdxl"), "flux1": ("flux1", "flux1.dev"), "sd15": ("sd15", "base"), "zimage": ("zimage", "cfg"), "anima": ("anima", "base"),
    "krea2": ("krea2", "raw_cfg"), "moss": ("moss", "base"), "qwen_image": ("qwen_image", "base"), "qwen_image21": ("qwen_image21", "base_cfg"),
    "h3": ("h3", "t2va"), "h3_image": ("h3_image", "t2i"), "wan21": ("wan", "t2v"), "wan22": ("wan", "ti2v_t2v"), "wan22.a14b": ("wan", "experts"),
    "wan21.s2v": ("wan_s2v", "clip0"), "wan21.animate": ("wan_animate", "anim0"), "wan21.animate2": ("wan_animate", "anim2"),
    "wan21.infinitetalk": ("wan_it", "clip0"), "wan21.humo": ("wan_mh", "humo17b_text"), "wan21.magref": ("wan_mh", "magref"),
    "flux2": ("flux2", "cfg"), "flux2.dev": ("flux2", "dev"), "flux3": ("flux3", "base"), "hunyuan_video15": ("hunyuan_video15", "t2v"), "ltx2": ("ltx2", "base"),
    "ideogram46": ("ideogram46", "dev"), "sana_video25": ("sana_video25", "fewstep"), "moss_sfx": ("moss_sfx", "base"),
}
OWN_SAMPLER = {  # families whose nodes run the network themselves: `settings.unread` answers for them
    "sensenova_u16", "ace_flash", "ace_step", "minimax_music3", "stable_audio", "yue2", "trellis2", "hunyuan3d", "hunyuan3d_paint", "pixal3d", "seedvr2", "relayvsr", "overtone",
    "kandinsky_imagesr", "direct3d_v3", "kandinsky_vsr", "obssplat", "loxi_edit",
}
NOT_DIFFUSION = {"dinov2", "dinov3", "pixal3d_encoder", "direct3d_v3_encoder", "hunyuan3d_vae", "hunyuan3d_paint_vae", "seedvr2_vae",
                 "kandinsky_vsr_vae", "kandinsky_vsr_upscaler"}  # encoders and VAEs

LARGER = {"sd15", "sdxl"}  # a 256 px picture: at the harness' 64 px the middle of the tiny UNet is one token, which has nothing to attend to

MODEL: dict[str, dict[str, Any]] = {
    "VariationSeed": dict(variation_seed=99, strength=0.9), "SetFlowShift": dict(shift_mode="sigma_shift", base_shift=0.5, max_shift=1.15, shift=9.0),
    "ModelSamplingOverride": dict(prediction="auto", shift_mode="shift", shift=9.0),
    "StepCache": dict(method="auto", threshold=5.0, start_percent=0.0, end_percent=1.0), "AdaptiveProjectedGuidance": dict(eta=0.0, norm_threshold=0.5, momentum=-0.5),
    "CFGZeroStar": dict(zero_init_steps=1), "FreSca": dict(scale_low=0.5, scale_high=3.0, freq_cutoff=2), "FreeU": dict(b1=1.5, b2=1.6, s1=0.5, s2=0.2),
    "MahiroGuidance": {}, "PerturbedAttentionGuidance": dict(scale=3.0), "SelfAttentionGuidance": dict(scale=2.0, blur_sigma=2.0),
    "SkipLayerGuidance": dict(layers="0", scale=3.0, start_percent=0.0, end_percent=1.0), "TangentialDampingCFG": {},
    "DetailDaemon": dict(detail_amount=0.5, start_percent=0.0, end_percent=1.0, bias=0.5), "DeepShrink": dict(block=1, factor=2.0, start_percent=0.0, end_percent=1.0),
    "DyPE": dict(method="yarn", base_size=256), "HyperTile": dict(tile_size=32, max_depth=3), "ContextWindows": dict(window_frames=5, overlap_frames=1),
    "AVPartSampling": dict(part="audio", denoise=0.0), "ModelAttention": dict(backend="sdpa"), "CompileModel": dict(mode="off"),
    "LTXGuidance": {}, "SeamlessTiling": dict(tile_x=True, tile_y=True),
}
CONDITIONING = ("ConditioningCombine", "ConditioningConcat", "ConditioningSetArea", "ConditioningSetAreaPercent", "ConditioningSetMask", "ReferenceLatent",
                "NormalizedAttentionGuidance", "PerpNegGuidance")  # `Case.conditioning`
SPEED = {"ModelAttention", "CompileModel"}
UNSEEN = {  # acts, but not so that a tiny network shows it
    ("sd15", "MahiroGuidance"), ("hunyuan_video15", "MahiroGuidance"), ("ltx2", "MahiroGuidance"),  # weighs by how far the two predictions point apart: here less than float32 tells
}
ELSEWHERE = {
    **dict.fromkeys(("LoadLoRA", "LoraStack", "PromptLoras", "LoraStrengthSchedule"), "a LoRA file: the LoRA chains of every family's harness; the loader names keys that match nothing"),
    "ApplyModelPatch": "a patch file says which family it is for, and the node refuses another",
    "ApplyControlPatch": "a control file says which family it is for, and the node refuses another", "ApplyPuLID": "refuses every model but FLUX.1",
    **dict.fromkeys(("WanAnimate2ToVideo", "WanAnimateToVideo", "WanFunControl", "WanHuMoToVideo", "WanImageToVideo", "WanInfiniteTalkToVideo", "WanMagrefToVideo",
                     "WanSoundToVideo", "WanVace"), "makes the inputs of one Wan model, and refuses another"),
}


class _Warnings(logging.Handler):
    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


class Refused(Exception):
    """A node ended with an error: its kind and message."""

    def __init__(self, kind: str, message: str) -> None:
        super().__init__(message)
        self.kind = kind


class Case:
    """A tiny chain run up to its Sampler; `sample(**inputs)` runs the Sampler with changed inputs."""

    def __init__(self, host: Any, steps: list[dict[str, Any]], larger: bool = False) -> None:
        if larger:
            steps = [{**s, "inputs": {**s["inputs"], "width": 256, "height": 256}} if s["node"] == "EmptyLatent" else s for s in steps]
        self.host = host
        self.values: dict[str, Any] = {}
        self.steps = steps
        at = next(i for i, s in enumerate(steps) if s["node"] == "Sampler")
        for step in steps[:at]:
            self.step(step["id"], step["node"], **step["inputs"])
        self.inputs = {**steps[at]["inputs"], "sampler": "euler", "scheduler": "simple", "steps": 3, "cfg": 3.0, "denoise": 1.0, "seed": 7}
        self.inputs.pop("sigmas", None)
        self.inputs.pop("cfg_rescale", None)
        self.text = next((s for s in steps[:at] if s["node"].startswith("TextEncode")), None)
        if "negative" not in self.inputs and self.text is not None:
            self.step("negative", self.text["node"], **{**self.text["inputs"], "text": "blurry low quality"})
            self.inputs["negative"] = {"$from": "negative.conditioning"}
        self.mask = host.resident(g.MaskValue(tensor=(torch.arange(64).float()[None, None, :] > 31).float().expand(1, 64, 64).contiguous()), "Mask")

    def step(self, id: str, node: str, **inputs: Any) -> dict[str, Any]:
        from graft_worker import _protocol as p
        from graft_worker.run_node import build_input

        host, spec = self.host, self.host.nodes[node]
        ports = {pt["name"]: pt for pt in spec.spec["inputs"]}
        free = {tp["name"] for tp in spec.spec["type_params"]}
        built = {k: v if isinstance(v, p.ValueDesc) else build_input(ports.get(k) or ports[k.split(".")[0]], v, self.values, free)
                 for k, v in inputs.items() if v is not None}
        host._task += 1
        host._sent.clear()
        host.executor.run(p.Execute(task=host._task, job="matrix", node_path=id, node_type=spec.node_type, entry=spec.entry, inputs=built,
                                    want=[o["name"] for o in spec.spec["outputs"]], preview=p.PreviewSpec(enabled=False, max_side=64, min_interval_ms=0)),
                          threading.Event())
        end = host._sent[-1]
        if not isinstance(end, p.WorkerResult):
            err = getattr(end, "error", end)
            raise Refused(str(getattr(err, "kind", "")), str(getattr(err, "message", err)))
        self.values.update({f"{id}.{port}": desc for port, desc in end.outputs.items()})
        return {port: host.value(desc) for port, desc in end.outputs.items()}

    def sample(self, id: str = "sampled", **inputs: Any) -> str:
        return chain.content_hash(self.step(id, "Sampler", **{**self.inputs, **inputs})["latent"])

    def on_model(self, node: str, **inputs: Any) -> str:
        self.step("set", node, model=self.inputs["model"], **inputs)
        return self.sample(model={"$from": "set.model"})

    def conditioning(self, node: str) -> str:
        """The Sampler's result with `node` behind the positive prompt, as it is used: an area beside a prompt for the whole picture."""
        mine, other = self.inputs["positive"], self.inputs["negative"]
        if node in ("ConditioningCombine", "ConditioningConcat"):
            names = ("items.0", "items.1") if node == "ConditioningCombine" else ("to", "from")
            self.step("set", node, **dict(zip(names, (mine, other))))
        elif node.startswith("ConditioningSet"):
            where = {"ConditioningSetMask": dict(mask=self.mask, strength=1.0, set_cond_area="default"),
                     "ConditioningSetAreaPercent": dict(x=0.0, y=0.0, width=0.5, height=1.0, strength=1.0),
                     "ConditioningSetArea": dict(x=0, y=0, width=64, height=64, strength=1.0)}[node]
            self.step("part", node, conditioning=mine, **where)
            self.step("set", "ConditioningCombine", **{"items.0": {"$from": "part.conditioning"}, "items.1": other})
            self.step("whole", "ConditioningCombine", **{"items.0": mine, "items.1": other})
            changed, plain = (self.sample(positive={"$from": f"{k}.conditioning"}) for k in ("set", "whole"))
            return self.sample() if changed == plain else changed
        elif node == "ReferenceLatent":
            self.step("set", node, conditioning=mine, latent={"$from": "base.latent"})
        elif node == "NormalizedAttentionGuidance":
            self.step("set", node, positive=mine, negative=other, scale=8.0, tau=2.5, alpha=0.5)
        else:
            # A third prompt: the tiny tokenizers write most texts with the same few tokens, so the negative one's numbers turned round.
            value = self.host.value(self.values[other["$from"]] if isinstance(other, dict) else other)
            turned = [g.CondEntry(cross_attn=e.cross_attn.flip(-1), pooled=e.pooled, extras={k: v + 7 if k == "t5_ids" else v for k, v in e.extras.items()})
                      for e in value.entries]
            empty = self.host.resident(g.ConditioningValue(value.arch, turned), f"Conditioning<{value.arch}>")
            self.step("set", node, positive=mine, empty=empty, neg_scale=1.0)
        return self.sample(positive={"$from": next(k for k in reversed(self.values) if k in ("set.conditioning", "set.positive"))})

    def settings(self) -> Iterator[tuple[str, Callable[[], str]]]:
        for node, inputs in MODEL.items():
            if node in self.host.nodes:
                yield node, lambda node=node, inputs=inputs: self.on_model(node, **inputs)
        for node in CONDITIONING:
            yield node, lambda node=node: self.conditioning(node)
        yield "Sampler.cfg", lambda: self.sample(cfg=7.0)
        yield "Sampler.negative", lambda: self.sample(negative=None)
        yield "Sampler.cfg_rescale", lambda: self.sample(cfg_rescale=0.7)
        yield "Sampler.model_2", lambda: self.sample(model_2=self.inputs["model"], cfg_2=9.0)
        yield "Sampler.cfg_2", lambda: self.sample(model_2=None, cfg_2=9.0)
        yield "Latent noise mask", self.masked

    def masked(self) -> str:
        """Repainting a part, against repainting the whole latent."""
        self.step("mask", "SetLatentNoiseMask", latent={"$from": "base.latent"}, mask=self.mask)
        whole = self.sample(latent={"$from": "base.latent"}, denoise=0.6)
        part = self.sample(latent={"$from": "mask.latent"}, denoise=0.6)
        return self.sample() if part == whole else part


def _hosted(harness: str, folder: Path) -> tuple[Any, dict[str, Any]]:
    if harness in ("sdxl", "flux1"):
        host = chain.host_for(legacy.PLUGIN)
        return host, {k: legacy.resident(host, v) for k, v in legacy.chains(host).items()}
    family = check_family._load(check_family.find(harness), f"graft_family_{harness}")
    return chain.host_for(check_family.REPO / family.PLUGIN), family.chains(family.write(folder, 0, check_family.REPO))


@contextlib.contextmanager
def case(arch: str) -> Iterator[Case]:
    """The family's tiny chain, run up to its Sampler."""
    harness, name = FAMILIES[arch]
    with tempfile.TemporaryDirectory(prefix="graft-matrix-", ignore_cleanup_errors=True) as tmp:
        host, chains = _hosted(harness, Path(tmp) / harness)
        yield Case(host, chains[name], larger=arch in LARGER)


@contextlib.contextmanager
def warnings() -> Iterator[list[str]]:
    """The warnings nodes write inside the block."""
    seen = _Warnings()
    log = logging.getLogger("graft")
    log.addHandler(seen)
    try:
        yield seen.lines
    finally:
        log.removeHandler(seen)


def answers(arch: str) -> dict[str, tuple[str, str]]:
    """What every setting does on the family `arch`."""
    out: dict[str, tuple[str, str]] = {}
    with case(arch) as run_up, warnings() as seen:
        base = run_up.sample(id="base")
        usual = set(seen)
        false = [line for line in seen if not line.startswith("CFG ")]  # the CFG a distilled model is given here
        out["(nothing set)"] = ("false alarm", " ".join(false)) if false else ("ok", "")
        for setting, run in run_up.settings():
            seen.clear()
            try:
                result = run()
            except Refused as err:
                named = err.kind in ("invalid_input", "unsupported") and bool(str(err))
                out[setting] = ("refused" if named else "crashed", str(err))
                continue
            said = [line for line in seen if line not in usual]
            if result != base:
                out[setting] = ("ok", "")
            elif said or (usual and setting in ("Sampler.cfg", "Sampler.negative")):
                out[setting] = ("warned", " ".join(dict.fromkeys(said or usual)))
            else:
                out[setting] = ("speed" if setting in SPEED else "unseen" if (arch, setting) in UNSEEN else "silent", "")
    return out


def main(names: list[str]) -> int:
    silent = 0
    for arch in names or FAMILIES:
        for setting, (answer, text) in answers(arch).items():
            silent += answer in ("silent", "crashed", "false alarm")
            print(f"{arch} | {setting} | {answer} | {text}", flush=True)
    return 1 if silent else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
