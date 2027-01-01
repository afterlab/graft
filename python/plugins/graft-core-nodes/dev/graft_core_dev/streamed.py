"""Every family's tiny chains with all weights streamed and no block resident, on a stand-in card (CPU, no GPU).

    python -m graft_core_dev.streamed [harness or case ...]

With little memory free a model runs a block at a time: a block's weights are on the card only during the block's own call, before and
after it they are on the CPU (`graft_worker.models.offload`). Code that uses a part of a block (`block.attn.to_k(x)`) or one of its
weights outside that call works on a card that holds the whole model and fails, or computes on the CPU, on a smaller one.

`problems(name)` runs the chains of a family's harness (`dev/**/families/<name>.py`, and the SDXL and FLUX.1 chains of `tiny.legacy`)
with every model whole on the card and then streamed, through the nodes, and reports every use of a waiting block's weight, every error
and every result that is not the whole model's, bit for bit. `case_problems` does the same for a network that no harness runs (`cases`).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import logging
import sys
import tempfile
import traceback
import wave
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import graft as g
import torch
from graft import loaders
from torch.utils._pytree import tree_leaves

from graft_core_dev import check_family
from graft_core_dev.tiny import chain, control_patches, legacy
from graft_core_dev.tiny.fake_cuda import CARD, FakeCuda, manager, tensors_in

SLOW = {"ace_step": {"edit": ("repaint", "cover", "join")}}  # steps that run the same networks once more for a minute; with `only` they run
LEGACY = ("sdxl", "flux1")  # tiny.legacy's chains: no harness file
# What only asks about a tensor. Code that then works where a waiting weight is shows itself by the next operation.
ASKS = {"device", "is_cuda", "shape", "dtype", "ndim", "is_meta", "layout", "requires_grad", "data", "names", "grad", "_backward_hooks",
        "is_sparse", "is_quantized", "itemsize"}
ASKS_CALL = {"size", "dim", "numel", "element_size", "ndimension", "is_floating_point", "is_complex", "untyped_storage", "data_ptr", "is_contiguous",
             "stride", "nelement", "__len__", "__hash__", "type", "requires_grad_", "detach", "is_inference"}
RAN: set[str] = set()  # the registered loaders that loaded a model in a run here, and the files whose `models.get` did


class Waiting(FakeCuda):
    """The stand-in card, which also notes every use of a streamed block's weight while the block waits on the CPU."""

    def __init__(self) -> None:
        super().__init__(free=1 << 34)
        self.weights: dict[int, tuple[str, Any]] = {}  # address of a waiting tensor -> its name, and the tensor: the address stays its own
        self.used: dict[str, None] = {}
        self.streamed: list[str] = []
        self.loading = 0

    def watch(self, module: Any, streamer: Any) -> None:
        names = {id(m): n for n, m in module.named_modules()}
        for b in streamer.blocks:
            for ref, t in b.refs:
                self.weights[t.data_ptr()] = (f"{type(module).__name__}.{names.get(id(ref.owner), '?')}.{ref.name}", t)

    def __torch_function__(self, func: Any, types: Any, args: tuple = (), kwargs: dict | None = None) -> Any:
        if self.loading:  # a file is read on the CPU; the libraries' loaders replace torch functions of their own
            return func(*args, **(kwargs or {}))
        name = getattr(func, "__name__", "")
        what = getattr(getattr(func, "__self__", None), "__name__", "") if name in ("__get__", "__set__") else ""
        if what not in ASKS and name not in ASKS_CALL:
            for t in tensors_in((args, kwargs or {})):
                if not t.is_meta and t.numel() and t.data_ptr() in self.weights and (at := _where()):
                    self.used[f"{self.weights[t.data_ptr()][0]} is used outside its block's call ({what or name} at {at})"] = None
        return super().__torch_function__(func, types, args, kwargs)


def _where() -> str | None:
    """The lines of the packs that run now (innermost first); None inside the streamer and the model manager, which move the weights."""
    frame, found = sys._getframe(2), []
    while frame is not None:
        path = Path(frame.f_code.co_filename)
        if path.name == "offload.py" and path.parent.name == "models":
            return None
        if len(found) < 3 and "graft" in str(path) and "site-packages" not in path.parts and path.parent.name != "tiny":
            found.append(f"{path.name}:{frame.f_lineno}")
        frame = frame.f_back
    return " < ".join(found) or "a library"


@contextlib.contextmanager
def card_manager(whole: bool, small: int = 1) -> Iterator[tuple[Waiting, Any]]:
    """The stand-in card and a new model manager on it, which streams every model with none of its blocks resident; `whole`: the card
    holds every model as a whole. `small`: tensors of fewer bytes stay on the card (64 KiB in the product; here the networks are tiny)."""
    from graft_worker.models import offload

    card = Waiting()
    models = manager(card)
    if not whole:
        models._stream_room = lambda _entry, _workspace, _keep=None: 0

    def install(torch_: Any, module: Any, onload: Any, *rest: Any, **kw: Any) -> Any:
        streamer = offload.install(torch_, module, onload, *rest, **kw)
        card.watch(module, streamer)
        card.streamed.append(type(module).__name__)
        return streamer

    def note(name: str, fn: Any) -> Any:
        return lambda descriptor: (RAN.add(name), fn(descriptor))[1]

    def get(key: str, *, load: Any, **kw: Any) -> Any:
        RAN.add(Path(sys._getframe(1).f_code.co_filename).as_posix().rpartition("/plugins/")[2])
        def loaded() -> Any:
            card.loading += 1
            try:
                return load()
            finally:
                card.loading -= 1

        return type(models).get(models, key, load=loaded, **kw)

    models.group_offload_hook, models.get = install, get
    with mock.patch.dict(loaders._LOADERS, {name: note(name, fn) for name, fn in loaders.loaders().items()}), \
            mock.patch.multiple(offload, SMALL=small, STACK_SHARE=0.0), \
            mock.patch.multiple(torch.cuda, init=lambda: None, reset_peak_memory_stats=lambda *_a: None, empty_cache=lambda: None), card:
        gc.collect()  # the models of the run before: hooks and entries hold each other
        yield card, models


@contextlib.contextmanager
def streamed(host: Any, *, whole: bool = False) -> Iterator[Waiting]:
    """`host` with the manager of `card_manager`."""
    ex = host.executor
    with card_manager(whole) as (card, models), mock.patch.multiple(ex, _models=models, device=lambda _i: CARD), \
            mock.patch.object(host, "models", models), mock.patch.object(ex._settings, "memory_mode", "auto" if whole else "sequential_offload"):
        yield card


def network(load: Callable[[], torch.nn.Module], call: Callable[[Any], Any], *, small: int = 1) -> Callable[[Any], Any]:
    """The case (see `cases`) of one network: `load` builds it on the CPU, `call` runs it and gives its tensors. `small` as in
    `card_manager`, for a network that uses tensors outside a call which are under 64 KiB at its real size."""
    def run(ctx: Any) -> Any:
        entry = ctx.models.get("network", load=load)
        with ctx.models.use(entry, device=CARD):
            return call(entry.module)

    run.small = small  # type: ignore[attr-defined]
    return run


def cases() -> dict[str, Callable[[Any], Any]]:
    """The networks no harness runs: `CASES` of every pack's `dev/**/streamed_cases.py`, name -> `run(ctx)`, which takes its models from
    `ctx.models` as a node does and returns the tensors, arrays or numbers it computed."""
    out: dict[str, Callable[[Any], Any]] = {}
    for p in sorted(check_family.REPO.glob("python/plugins/*/dev/**/streamed_cases.py")):
        out |= check_family._load(p, f"graft_streamed_{p.parent.name}").CASES
    return out


def case_problems(name: str, run: Callable[[Any], Any], *, seen: list[str] | None = None) -> list[str]:
    """What goes wrong in a case when its models stream."""
    results, out = [], []
    for whole in (True, False):
        with card_manager(whole, getattr(run, "small", 1)) as (card, models), torch.random.fork_rng(devices=[]), torch.inference_mode():
            torch.manual_seed(0)
            nothing = lambda *_a, **_k: None  # noqa: E731
            models.begin_task("gpu" if whole else "sequential_offload")
            ctx = SimpleNamespace(models=models, device=CARD, check_cancelled=nothing, progress=nothing, log=logging.getLogger("graft.streamed"))
            try:
                results.append([torch.as_tensor(t).detach().to("cpu") for t in tree_leaves(run(ctx))])
            except Exception as err:  # noqa: BLE001 - every case is reported
                at = [f for f in traceback.extract_tb(err.__traceback__) if "graft_" in f.filename and f.filename != __file__ and "fake_cuda" not in f.filename]
                out.append(f"{name}: {type(err).__name__}: {str(err)[:300]} at {Path(at[-1].filename).name}:{at[-1].lineno}" if at else f"{name}: {err!r}")
                if whole:
                    return out
        if whole == bool(card.streamed):
            out.append(f"{name}: the whole model was streamed" if whole else f"{name}: nothing was streamed")
    out += [f"{name}: {use}" for use in card.used]
    if len(results) == 2 and (len(results[0]) != len(results[1]) or not all(map(torch.equal, *results))):
        out.append(f"{name}: the result is not the whole model's")
    if seen is not None:
        seen += card.streamed
    return out


def packs_loaders() -> list[str]:
    """The model loaders that Graft's packs register."""
    for manifest in sorted(check_family.REPO.glob("python/plugins/*/graft-plugin.json")):
        chain.host_for(manifest.parent)
    return sorted(name for name in loaders.loaders() if name.startswith("graft_"))


ENCODERS = "checks.stream_devices runs the encoder and language model classes"
RESIDENT = "the chains sdxl and flux1 of tiny.legacy put the network in the manager themselves"
# What loads a model (a registered loader, a file with `ctx.models.get`) and is not run by a harness: the cases of its networks, or why none.
BESIDE: dict[str, tuple[str, ...] | str] = {
    "graft_core.sdxl_unet": RESIDENT, "graft_core.flux_transformer": RESIDENT, "graft-core-nodes/src/graft_core/flux/nodes.py": RESIDENT,
    "graft_core.flux_encoders": ENCODERS, "graft_core.sdxl_clip": ENCODERS, "graft_core.llm": ENCODERS,
    "graft-core-nodes/src/graft_core/text/nodes.py": ENCODERS,
    "graft_core.wan_fun_dit": ("wan.fun",), "graft-core-nodes/src/graft_core/families/wan/fun/nodes.py": ("wan.fun",),
    "graft_core.wan_scail_dit": ("wan.scail",), "graft-core-nodes/src/graft_core/families/wan/scail/nodes.py": ("wan.scail",),
    "graft_core.wan_vace_dit": ("wan.vace",), "graft-core-nodes/src/graft_core/families/wan/vace/nodes.py": ("wan.vace",),
    "graft_core.wan_humo_whisper": ("wan.humo_whisper",),
    "graft-core-nodes/src/graft_core/image/upscale.py": ("upscale.esrgan",),
    "graft-core-nodes/src/graft_core/text/captioning/nodes.py": ("tagger",),  # Florence-2: checks.stream_devices
    "graft-core-nodes/src/graft_core/patches/model_patch.py": "for the patch kinds of other plugins; Graft's own load in patches/control.py",
    "graft_control.clip_vision": ("clip_vision",), "graft_control.image_encoder": ("siglip",), "graft_control.redux": ("redux",),
    "graft_control.sdxl_controlnet": ("controlnet.sdxl", "controlnet.union"), "graft_control.flux_controlnet": ("controlnet.flux",),
    "graft_control.t2i_adapter": ("t2i_adapter",), "graft_control.ip_adapter_proj": ("ipadapter.projection", "ipadapter.resampler"),
    "graft_control.ip_adapter_layers": ("ipadapter.layers",), "graft_control.identity_layers": ("ipadapter.layers",),
    "graft-control/src/graft_control/instantid/node.py": ("ipadapter.resampler",), "graft_control.pulid_ca": ("pulid.cross_attentions",),
    "graft-control/src/graft_control/pulid/node.py": ("pulid.eva_clip", "pulid.idformer", "annotator.face_parser"),
    "graft-control/src/graft_control/preprocess/common.py": (
        "annotator.hed", "annotator.lineart", "annotator.lineart_anime", "annotator.pidinet", "annotator.mlsd", "annotator.depth_anything",
        "annotator.depth_anything_3", "annotator.upernet"),
    "graft-detect/src/graft_detect/birefnet_nodes.py": ("birefnet",), "graft-detect/src/graft_detect/nodes.py": ("yolo", "sam"),
    "graft-detect/src/graft_detect/sam3_nodes.py": ("sam3",),
    "graft-media/src/graft_media/interp/nodes.py": ("frame_interp.rife", "frame_interp.film"),
    "graft-mmaudio/src/graft_mmaudio/nodes.py": ("mmaudio.16k", "mmaudio.44k"),
    "graft-restore/src/graft_restore/faces/network.py": ("restoreformer++", "gfpgan"),
    "graft_restore.taomate.upsampler": ("taomate.upsampler",),
    "graft-stems/src/graft_stems/nodes.py": ("roformer.bs", "roformer.mel_band", "demucs"),
    "graft-tts/src/graft_tts/chatterbox/nodes.py": ("chatterbox.english", "chatterbox.turbo"),
    "graft-tts/src/graft_tts/kokoro/nodes.py": ("kokoro",), "graft-tts/src/graft_tts/whisper/nodes.py": ("whisper",),
    "graft-tts/src/graft_tts/cohere/nodes.py": ("cohere",), "graft-tts/src/graft_tts/voxcpm/nodes.py": ("voxcpm2",),
    "graft-tts/src/graft_tts/omnivoice/nodes.py": ("omnivoice",),
    "graft-tts/src/graft_tts/qwen3tts/nodes.py": ("qwen3_tts.base", "qwen3_tts.custom_voice"),
}


def harnesses() -> list[str]:
    """The harness files of every pack that write tiny files and chains, and the two families without one."""
    found = {p.stem for where in ("python", "examples") for p in check_family.REPO.glob(f"{where}/plugins/*/dev/**/families/*.py")
             if "\ndef chains(" in p.read_text(encoding="utf-8")}
    return [*LEGACY, *sorted(found)]


def _read_wav(_ctx: Any, path: Path, *, start: float = 0.0, duration: float = 0.0, rate: int = 0) -> g.AudioValue:
    """A chain's 16-bit sound file without ffmpeg, which a CI runner need not have."""
    with wave.open(str(path)) as f:
        pcm = torch.frombuffer(bytearray(f.readframes(f.getnframes())), dtype=torch.int16).reshape(-1, f.getnchannels())
        if f.getsampwidth() != 2 or start or rate:
            raise ValueError(f"{path.name}: only a whole 16-bit file is read here")
        return g.AudioValue((pcm[: round(duration * f.getframerate()) or None].t().float() / 32768)[None], f.getframerate())


def _shorter(step: dict[str, Any]) -> dict[str, Any]:
    """At most 4 seconds of sound: the audio autoencoders take most of the time. (A plan of ACE-Step's language model has 10 at least.)"""
    seconds = step.get("inputs", {}).get("duration")
    if not isinstance(seconds, (int, float)) or seconds <= 4 or step["node"] == "AceStepPlan":
        return step
    return {**step, "inputs": {**step["inputs"], "duration": 4.0}}


def _short(text: str) -> str:
    """A failed step in one line: its name, the packs' innermost line and the error."""
    lines = [ln.strip() for ln in text.replace("\\n", "\n").splitlines()]
    files = [ln for ln in lines if ln.startswith('File "') and "/src/graft_" in ln.replace("\\", "/")]
    at = files[-1].replace("\\", "/").rpartition("/src/")[2] if files else ""
    return f"{lines[0].partition(' failed')[0]}: {text.rpartition('message=')[2][:300]} at {at}"


def problems(name: str, *, only: str | None = None, seen: list[str] | None = None) -> list[str]:
    """What goes wrong in the chains of harness `name` (the one called `only`) when every model streams."""
    out: list[str] = []
    with tempfile.TemporaryDirectory(prefix="graft-streamed-", ignore_cleanup_errors=True) as tmp:
        if name in LEGACY:
            host = chain.host_for(legacy.PLUGIN)
            made = lambda: {k: legacy.resident(host, v) for k, v in legacy.chains(host).items() if k.startswith(name)}  # noqa: E731
        else:
            fam = check_family._load(check_family.find(name), f"graft_family_{name}")
            check_family.beside(fam)
            host = chain.host_for(check_family.REPO / fam.PLUGIN)
            files = fam.write(Path(tmp) / name, 0, check_family.REPO)

            def made() -> dict[str, Any]:
                chains = {which: [_shorter(step) for step in steps] for which, steps in fam.chains(files).items()}
                if only is None:
                    chains |= {which: [s for s in chains[which] if s["id"] not in leave] for which, leave in SLOW.get(name, {}).items()}
                if name in control_patches.CHAINS:
                    chains["control"] = control_patches.chain(name, fam, chains[control_patches.CHAINS[name]], Path(tmp))
                return chains

        done: list[set[str]] = []
        for which, steps in sorted(made().items(), key=lambda c: -len(c[1])):
            same = {repr({**step, "inputs": {**step.get("inputs", {}), "seed": 0}}) for step in steps}
            if only not in (None, which) or only is None and any(same <= longer for longer in done):
                continue  # a longer chain has all of its steps, seeds aside
            done.append(same)
            sound = any(step["node"] == "LoadAudioClip" for step in steps)
            reader = mock.patch("graft_media.typed_io.read_audio", _read_wav) if sound else contextlib.nullcontext()
            with reader, streamed(host, whole=True) as card:
                want = chain.run(host, made()[which])
            if card.streamed:
                out.append(f"{name}.{which}: the whole run streamed {card.streamed}")
            with reader, streamed(host) as card:
                try:
                    got = chain.run(host, made()[which])
                    out += [f"{name}.{which}: {k} is not the whole model's" for k, o in want.outputs.items() if got.outputs[k].hash != o.hash]
                except RuntimeError as err:
                    out.append(f"{name}.{which}: {_short(str(err))}")
            out += [f"{name}.{which}: {use}" for use in card.used]
            if seen is not None:
                seen += card.streamed
    return out


# Seconds of what a run does on the slowest runner of the CI (AMD EPYC 7763), two side by side on its 4 processors, to share it among the
# processes; the rest counts 20.
COSTS = {"h3": 397, "ace_step": 330, "h3_image": 293, "cases": 290, "kandinsky_vsr": 170, "ace_flash": 164, "direct3d_v3": 164, "qwen_image": 98,
         "obssplat": 92, "pixal3d": 90, "minimax_music3": 85, "wan_animate": 67, "ltx2": 67, "sharp": 44, "kandinsky_sr": 42, "encoders": 40,
         "bfloat16": 40, "splat_training": 40, "qwen_image21": 38, "krea2": 35, "sana_video25": 34, "flux2": 32}


def share(spec: str) -> set[str]:
    """What the job `spec` ("2/4": the second of four) runs: every family (by harness name), "cases" (every other network), "encoders" (the
    encoders, language models and VAEs) and "bfloat16" (one small network computed in bf16), given to the job with the least to do so far,
    the longest first."""
    index, count = (int(n) for n in spec.split("/"))
    load, mine = [0] * count, set()
    for unit in sorted([*harnesses(), "cases", "encoders", "bfloat16"], key=lambda u: (-COSTS.get(u, 20), u)):
        job = min(range(count), key=lambda j: (load[j], j))
        load[job] += COSTS.get(unit, 20)
        if job == index - 1:
            mine.add(unit)
    return mine


def uncovered(ran: Iterable[str]) -> list[str]:
    """The loaders of the packs and the files with `ctx.models.get` that no run in `ran` loaded a model with, and that `BESIDE` does not
    explain: a new loader or a new node that loads a model needs a harness, or a case that `BESIDE` names."""
    files = {p.relative_to(check_family.REPO / "python/plugins").as_posix() for p in check_family.REPO.glob("python/plugins/*/src/**/*.py")
             if "ctx.models.get(" in p.read_text(encoding="utf-8")}
    return sorted((files | set(packs_loaders())) - set(ran) - BESIDE.keys())


def main(argv: list[str] | None = None) -> int:
    if argv is None and sys.argv[1:2] == ["coverage"]:  # python -m graft_core_dev.streamed coverage ran-*.json: the runs of all jobs together
        ran = {name for path in sys.argv[2:] for name in json.loads(Path(path).read_text(encoding="utf-8"))}
        missing = uncovered(ran)
        print(f"{len(ran)} loaders and files ran a model; not run by any, not in BESIDE: {missing or 'none'}")
        return 1 if missing or not ran else 0
    ap = argparse.ArgumentParser(prog="streamed", description=__doc__.split("\n\n")[0])
    ap.add_argument("harness", nargs="*")
    ap.add_argument("--chain")
    args = ap.parse_args(argv)
    logging.getLogger("graft").setLevel(logging.ERROR)
    bad = 0
    extra = cases()
    for name in args.harness or [*harnesses(), *extra]:
        seen: list[str] = []
        found = case_problems(name, extra[name], seen=seen) if name in extra else problems(name, only=args.chain, seen=seen)
        bad += bool(found)
        print(f"{name}: {'FAIL' if found else 'ok'}; streamed {', '.join(dict.fromkeys(seen))}", flush=True)
        for p in found:
            print(f"    {p[:1500]}", flush=True)
    print(f"models loaded by {', '.join(sorted(RAN))}", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
