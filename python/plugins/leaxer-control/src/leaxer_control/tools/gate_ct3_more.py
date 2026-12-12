"""More CT3 gate sections: feathered and batched ApplyControlNet masks, and the memory section (VRAM and host RAM
of a stacked-control hires pass per memory mode, on the real card or an emulated smaller one, with the host's one
out-of-memory retry). Mixed into `gate_ct3.Gate`; dev tooling, no node imports it."""

from __future__ import annotations

import os
import subprocess
import time
from typing import Any, Callable

import leaxer as lx
import torch

from leaxer_control.tools.gate_ct3_support import GIB, labelled_sheet, short
from leaxer_core.image.gate_host import SinkHost
from leaxer_core.image.tensors import to_pil

MODES = ("gpu", "auto", "model_offload", "sequential_offload")


def _status_kib(field: str) -> int:
    with open("/proc/self/status", encoding="ascii") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    return 0


def _meminfo_kib(field: str) -> int:
    with open("/proc/meminfo", encoding="ascii") as f:
        for line in f:
            if line.startswith(field + ":"):
                return int(line.split()[1])
    return 0


def reset_peak_rss() -> None:
    """Linux: writing 5 to clear_refs resets VmHWM (the peak resident set) to the current RSS."""
    with open("/proc/self/clear_refs", "w", encoding="ascii") as f:
        f.write("5")


def host_ram() -> str:
    pinned = torch.cuda.host_memory_stats().get("allocated_bytes.current", 0) if torch.cuda.is_available() else 0
    return (f"RSS {_status_kib('VmRSS') / (1 << 20):.2f} GiB (peak since reset {_status_kib('VmHWM') / (1 << 20):.2f}), "
            f"pinned host memory {pinned / GIB:.2f} GiB, system MemAvailable {_meminfo_kib('MemAvailable') / (1 << 20):.1f} GiB")


def device_use() -> tuple[float, float, float]:
    """(GiB used on the device by every process, by this one, card total) from nvidia-smi."""
    def query(*args: str) -> list[list[str]]:
        out = subprocess.run(["nvidia-smi", *args, "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True).stdout
        return [[x.strip() for x in line.split(",")] for line in out.strip().splitlines() if line.strip()]

    used, total = (float(x) for x in query("--query-gpu=memory.used,memory.total")[0])
    mine = sum(float(m) for pid, m in query("--query-compute-apps=pid,used_memory") if pid == str(os.getpid()))
    return used / 1024, mine / 1024, total / 1024


class Failed(RuntimeError):
    """A node failed for good with out_of_memory (after the host's one retry in auto mode)."""


def _failure(exc: BaseException) -> str | None:
    """The worker's error message when `exc` is an out-of-memory failure, else None."""
    text = str(exc)
    return SinkHost.why(exc) if "out_of_memory" in text else None


class MaskAndMemory:
    """Sections `feather`, `maskbatch` and `oom` (needs Gate's building blocks)."""

    h: Any
    say: Callable[[str], None]
    _peaks: list[float]

    # -- masks --

    def _profile(self, m: torch.Tensor, columns: int = 8) -> str:
        """Mean of a [1, H, W] (or [1, 1, H, W]) mask in `columns` vertical bands, left to right."""
        m = m.reshape(m.shape[-2], m.shape[-1])
        bands = torch.tensor_split(m, columns, dim=1)
        return " ".join(f"{float(b.mean()):.2f}" for b in bands)

    def feather(self) -> None:
        self.say("== ApplyControlNet with feathered masks: the left-half mask through MaskFeather, and a left-to-right ramp")
        self.need_one()
        _, fh, fw, _ = self.canny.shape
        hard = torch.zeros(1, fh, fw)
        hard[:, :, : fw // 2] = 1.0
        soft = self.node(self.c, "MaskFeather", mask=(lx.MaskValue(hard), "Mask"), radius=96).outputs["mask"].tensor
        ramp = torch.linspace(1.0, 0.0, fw).expand(1, fh, fw).contiguous()
        cells = [(to_pil(self.results["render-canny"][0]), "canny 0.8, no mask")]
        for label, m in (("hard left half", hard), ("left half, MaskFeather 96 px", soft), ("ramp 1 -> 0, left to right", ramp)):
            self.say(f"  {label}: mask {tuple(m.shape)}, band means {self._profile(m)}")
            p, n = self.control(self.pos, self.neg, "canny", self.canny, strength=0.8, mask=(lx.MaskValue(m), "Mask"))
            self.tap.masks.clear()
            self.tap.active = True
            lat, _ = self.sample(p, n, self.latent, f"canny 0.8 under the {label} mask")
            self.tap.active = False
            reg, prepared = self.tap.masks[0]
            row = prepared[0, 0, prepared.shape[2] // 2]
            edge = [i for i in range(1, row.shape[0]) if (row[i - 1] > 0.5) != (row[i] > 0.5)]
            ramp_px = int(((row > 0.02) & (row < 0.98)).sum())
            self.say(f"    mask as the control received it ({prepared.shape[3]}x{prepared.shape[2]}, {'whole frame' if reg is None else reg}): "
                     f"band means {self._profile(prepared)}; middle row: 0.5 crossing at x={edge[:2]}, {ramp_px} px between 0.02 and 0.98")
            slug = label.split(",")[0].replace(" ", "-").replace(">", "").replace("--", "-")
            image = self.decode(lat, f"render-mask-{slug}", f"canny 0.8, {label}")
            d = (image - self.results["render-canny"]).abs().mean(dim=(0, 1, 3))  # per column
            self.say(f"    change to the unmasked canny render per band (of 255): "
                     + " ".join(f"{float(b.mean()) * 255:.1f}" for b in torch.tensor_split(d, 8)))
            cells += [(to_pil(m[0][..., None].expand(-1, -1, 3)), f"mask: {label}"), (to_pil(image[0]), f"canny 0.8, {label}")]
        labelled_sheet(cells, columns=3).save(self.out / "feather-compare.png")

    def maskbatch(self) -> None:
        self.say("== mask batch: a latent batch of 2 with the mask batch [left half, right half] against each mask repeated")
        self.need_one()
        _, fh, fw, _ = self.canny.shape
        left, right = torch.zeros(1, fh, fw), torch.zeros(1, fh, fw)
        left[:, :, : fw // 2] = 1.0
        right[:, :, fw // 2 :] = 1.0
        latent2 = self.node(self.c, "EmptyLatent", quiet=True, arch="sdxl", preset="custom", width=self.latent.samples.shape[-1] * 8,
                            height=self.latent.samples.shape[-2] * 8, batch=2).outputs["latent"]
        rows: dict[str, list[str]] = {}
        cells = []
        for label, m in (("[left, right]", torch.cat([left, right])), ("[left] repeated", left), ("[right] repeated", right)):
            p, n = self.control(self.pos, self.neg, "canny", self.canny, strength=0.8, mask=(lx.MaskValue(m), "Mask"))
            lat, _ = self.sample(p, n, latent2, f"batch 2, mask {label}")
            rows[label] = [short(lat.samples[i : i + 1].contiguous()) for i in range(2)]
            slug = label.replace("[", "").replace("]", "").replace(", ", "-").replace(" ", "-")
            image = self.node(self.c, "VAEDecode", quiet=True, vae=(self.ck["vae"], "Vae<sdxl>"), latent=(lat, "Latent<sdxl>")).outputs["image"].tensor
            for i in range(2):
                self.sheet.append((self.h.save(image[i : i + 1], f"render-maskbatch-{slug}-{i}.png"), f"batch row {i}, mask {label}"))
                cells.append((to_pil(image[i]), f"row {i}, mask {label}"))
            self.say(f"    rows {rows[label]}")
        ok0 = rows["[left, right]"][0] == rows["[left] repeated"][0]
        ok1 = rows["[left, right]"][1] == rows["[right] repeated"][1]
        self.say(f"  row 0 of [left, right] vs row 0 of [left] repeated: {'IDENTICAL' if ok0 else 'DIFFERENT'}; "
                 f"row 1 vs row 1 of [right] repeated: {'IDENTICAL' if ok1 else 'DIFFERENT'}")
        labelled_sheet(cells, columns=2).save(self.out / "maskbatch-compare.png")
        p, n = self.control(self.pos, self.neg, "canny", self.canny, strength=0.8, mask=(lx.MaskValue(torch.cat([left, right, left])), "Mask"))
        try:
            self.sample(p, n, latent2, "batch 2, mask batch of 3")
            self.say("  mask batch 3 on a latent batch 2: NOT REFUSED")
        except Exception as exc:  # noqa: BLE001 - the gate prints the worker's error
            self.say(f"  mask batch 3 on a latent batch 2 -> refused: {SinkHost.why(exc)}")

    # -- memory --

    def host_step(self, what: str, fn: Callable[[], Any]) -> Any:
        """Run one node as the host does: on an out-of-memory failure in auto mode it runs the node once more
        with `oom_retry`. Raises `Failed` when the node failed for good with out_of_memory."""
        mode = self.h.core.executor._settings.memory_mode
        try:
            return self._peaked(fn())
        except Exception as exc:  # noqa: BLE001
            why = _failure(exc)
            if why is None:
                raise
            self.say(f"    {mode}: {what} FAILED out_of_memory: {why}")
            if mode != "auto":
                raise Failed(why) from None
        with self.h.oom_retry():
            try:
                out = self._peaked(fn())
            except Exception as exc:  # noqa: BLE001
                why = _failure(exc)
                if why is None:
                    raise
                self.say(f"    {mode}: {what} FAILED again on the host's oom_retry: {why}")
                raise Failed(why) from None
        self.say(f"    {mode}: {what} succeeded on the host's oom_retry")
        return out

    def _peaked(self, ran: Any) -> Any:
        self._peaks.append(ran.peak)
        return ran

    def _decode(self, mode: str, lat: Any, tiled: bool) -> None:
        name = f"oom-hires-{mode}" + ("-tiled" if tiled else "")
        free, total = torch.cuda.mem_get_info()
        alloc, reserved = torch.cuda.memory_allocated() / GIB, torch.cuda.memory_reserved() / GIB
        s0 = torch.cuda.memory_stats()
        try:
            d = self.host_step("VAEDecode" + (" tiled" if tiled else ""), lambda: self.node(
                self.c, "VAEDecode", quiet=True, vae=(self.ck["vae"], "Vae<sdxl>"), latent=(lat, "Latent<sdxl>"), tiled=tiled))
        except Failed:
            d = None
        s1 = torch.cuda.memory_stats()
        retries, ooms = s1.get("num_alloc_retries", 0) - s0.get("num_alloc_retries", 0), s1.get("num_ooms", 0) - s0.get("num_ooms", 0)
        head = (f"  {mode}: decode{' (tiled 512/64)' if tiled else ''}: before it {free / GIB:.2f} GiB free of {total / GIB:.2f} on the device, "
                f"{alloc:.2f} GiB allocated / {reserved:.2f} reserved by this process")
        if d is None:
            self.say(f"{head}; FAILED; allocator retries {retries}, torch OOMs {ooms}")
            return
        image = d.outputs["image"].tensor
        self.sheet.append((self.h.save(image, f"{name}.png"), f"hires decode, {mode}{', tiled' if tiled else ''}"))
        self.say(f"{head}; {d.ms} ms, peak {d.peak:.2f} GiB, image {tuple(image.shape)} {short(image)}; allocator retries {retries}, "
                 f"torch OOMs {ooms}")

    def oom(self) -> None:
        cap = self.h.core.models.backend.capacity() or 0
        used, mine, total = device_use()
        self.say(f"== memory: stacked controls (canny 0.6 + union depth 0.6), hires 1.5x, 1344x1728 decode per mode; card {total:.2f} GiB, "
                 f"the manager plans for {cap / GIB:.2f} GiB{' (emulated card)' if self.a.vram_cap_gib else ''}; "
                 f"other processes hold {used - mine:.2f} GiB, this one {mine:.2f}")
        self.need_stack()
        p, n = self.stack_cond
        for mode in MODES:
            self.h.set_mode(mode)
            self._peaks.clear()
            reset_peak_rss()
            t0 = time.time()
            self.say(f"  {mode}: start, every model on the CPU; host: {host_ram()}")
            try:
                first = self.sample(p, n, self.latent, f"{mode}: stacked first pass")
                up = self.node(self.c, "LatentUpscale", quiet=True, latent=(first[0], "Latent<sdxl>"), method="bicubic", mode="by_factor",
                               factor=1.5).outputs["latent"]
                hires = self.sample(p, n, up, f"{mode}: stacked hires pass", denoise=0.5)
            except Failed:
                self.say(f"  {mode}: no hires image in this mode")
                continue
            self.say(f"  {mode}: manager after the hires pass: " + " | ".join(x for x in hires[1].logs if "leaxer.models" in x)[-500:])
            self._decode(mode, hires[0], tiled=False)
            if mode in ("gpu", "auto"):
                self._decode(mode, hires[0], tiled=True)
            used, mine, _ = device_use()
            self.say(f"  {mode}: done in {time.time() - t0:.1f} s; peak VRAM of the mode's nodes {max(self._peaks, default=0):.2f} GiB; "
                     f"device now {used:.2f} GiB used ({mine:.2f} by this process); host: {host_ram()}")
        self.h.set_mode("gpu")
