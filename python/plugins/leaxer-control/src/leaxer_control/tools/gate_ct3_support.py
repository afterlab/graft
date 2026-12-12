"""Plumbing of the CT3 gate: the in-process hosts, a node runner that prints the worker's logs, a tap on hint
preparation (to look at the hint a tile or a face crop received), the FaceDetailer graph run with the region
wiring, memory-mode switching and image sheets. Dev tooling; no node imports it."""

from __future__ import annotations

import dataclasses
import json
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import leaxer as lx
import torch
from PIL import Image

from leaxer_control import hint as hints
from leaxer_control.tools import seam_shim
from leaxer_core.image.gate_host import SinkHost, sheet
from leaxer_core.image.tensors import to_pil
from leaxer_core.tools.gate_runner import PLUGIN_ROOT as CORE_ROOT
from leaxer_core.tools.parity.images import tensor_hash

CONTROL_ROOT = Path(__file__).resolve().parents[3]
DETECT_ROOT = CORE_ROOT.parent / "leaxer-detect"
GIB = float(1 << 30)


@dataclass
class Ran:
    outputs: dict[str, Any]
    logs: list[str]
    ms: int
    peak: float  # GiB, reset by the executor when the node starts


class Hosts:
    """The core pack and this plugin on the worker's executor, in one process (one environment group)."""

    def __init__(self, out: Path):
        self.out = out
        self.core = SinkHost(CORE_ROOT)  # first: the manifest hash check depends on the order node modules are imported
        self.shim = seam_shim.install()
        self.control = SinkHost(CONTROL_ROOT)
        self.lines: list[str] = []

    def say(self, text: str) -> None:
        print(text, flush=True)
        self.lines.append(text)

    def run(self, host: SinkHost, node: str, quiet: bool = False, **inputs: Any) -> Ran:
        t = time.time()
        r = host.run(node, inputs)
        ran = Ran(r.outputs, r.logs, int((time.time() - t) * 1000), (r.peak_vram_bytes or 0) / GIB)
        if not quiet:
            self.say(f"  {node}: {ran.ms} ms, peak VRAM {ran.peak:.2f} GiB")
            for line in r.logs:
                if "leaxer.node" in line or "control" in line:
                    self.say(f"    | {line}")
        return ran

    def refused(self, host: SinkHost, node: str, **inputs: Any) -> str:
        try:
            host.run(node, inputs)
        except Exception as exc:  # noqa: BLE001 - the gate prints the worker's error
            return SinkHost.why(exc)
        return "NOT REFUSED"

    def set_mode(self, mode: str) -> None:
        """The worker's memory mode for the next nodes; every model goes back to the CPU first, so each mode
        starts from the same placement."""
        self.core.executor._settings.memory_mode = mode
        for key in list(self.core.models._entries):
            self.core.models.offload(key, "cpu")
        torch.cuda.empty_cache()

    @contextmanager
    def oom_retry(self) -> Iterator[None]:
        """The host's one automatic retry after an out-of-memory failure: the node runs again with
        `hints.oom_retry` set, which moves the memory manager one level down."""
        real = self.core.executor.run
        self.core.executor.run = lambda execute, cancel: real(dataclasses.replace(execute, hints=dataclasses.replace(execute.hints, oom_retry=True)), cancel)
        try:
            yield
        finally:
            self.core.executor.run = real

    def save(self, image: torch.Tensor, name: str) -> Image.Image:
        pil = to_pil(image[0])
        pil.save(self.out / name)
        return pil

    def keep_log(self, name: str = "gate_ct3.log") -> None:
        with open(self.out / name, "a", encoding="utf-8") as f:
            f.write("\n".join(self.lines) + "\n")
        self.lines.clear()


def img(t: torch.Tensor) -> tuple[lx.ImageValue, str]:
    return (lx.ImageValue(t), "Image")


def short(t: torch.Tensor) -> str:
    return tensor_hash(t)[:16]


@dataclass
class HintTap:
    """Records every hint `leaxer_control.hint.prepare` produces (with the region it was cut to)."""

    seen: list[tuple[Any, torch.Tensor]] = field(default_factory=list)
    masks: list[tuple[Any, torch.Tensor]] = field(default_factory=list)  # control masks as prepared for the latent frame
    active: bool = False

    def __post_init__(self) -> None:
        original = hints.prepare

        def prepare(image: torch.Tensor, width: int, height: int, mode: str, region: Any = None) -> torch.Tensor:
            out = original(image, width, height, mode, region)
            if self.active:
                (self.seen if out.shape[1] == 3 else self.masks).append((region, out.detach().float().cpu()))
            return out

        hints.prepare = prepare


def labelled_sheet(cells: list[tuple[Image.Image, str]], columns: int, cell: int = 384) -> Image.Image:
    return sheet([c for c, _ in cells], [label for _, label in cells], columns=columns, cell=cell)


def detailer_run(core: SinkHost, detect: SinkHost, regions: bool):
    """The shipped FaceDetailer file, node by node; with `regions`, every Sampler call of the face list runs with
    its detection's crop as the region (the `CropToMask.crop -> Sampler.region` link of contract section 8)."""
    from leaxer_detect.gate_graph import GraphRun

    manifests = {"leaxer.core": json.loads((CORE_ROOT / "leaxer-plugin.json").read_text()),
                 "leaxer.detect": json.loads((DETECT_ROOT / "leaxer-plugin.json").read_text())}

    class DetailerRun(GraphRun):
        sampled = 0

        def call(self, host: Any, spec: dict, args: dict) -> dict:
            if spec["id"] != "Sampler" or not regions:
                return super().call(host, spec, args)
            crop_node = next(n for n, d in self.doc["nodes"].items() if d["type"].endswith("/CropToMask"))
            c = self.values[crop_node]["crop"][self.sampled]
            self.sampled += 1
            region = seam_shim.Region(c.x, c.y, c.width, c.height, c.image_width, c.image_height)
            self.log.append(f"Sampler call {self.sampled}: region {region}")
            with seam_shim.region_scope(region):
                return super().call(host, spec, args)

    return DetailerRun(DETECT_ROOT / "subgraphs" / "face_detailer.leaxer.json", {"leaxer.core": core, "leaxer.detect": detect},
                       manifests, "sdxl")
