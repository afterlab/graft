"""Media gate: the video and audio nodes through the worker's own executor (in-process node host), output written
where the evidence goes. Dev tooling; the nodes never import it. CPU only.

    python -m leaxer_media.gate --clip <video with audio> --out <evidence dir>            # the whole gate
    python -m leaxer_media.gate --clip <video> --out <dir> --section missing               # one section (see SECTIONS)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import leaxer as lx
import numpy as np
import torch
from leaxer_worker import _protocol as p
from leaxer_worker import context as worker_context
from PIL import Image, ImageDraw

from leaxer_core.image.gate_host import SinkHost, sheet
from leaxer_core.image.tensors import to_pil
from leaxer_media import ffmpeg as ff

PLUGIN_ROOT = Path(__file__).resolve().parents[2]
META: dict[str, dict] = {}  # FileValue.meta by path: the worker boundary does not carry it yet


def _record_meta() -> None:
    for name in dir(worker_context):
        cls = getattr(worker_context, name)
        if isinstance(cls, type) and hasattr(cls, "emit_file"):
            real = cls.emit_file

            def emit(self, path, mime, *, meta=None, _real=real):  # noqa: ANN001
                META[str(path)] = dict(meta or {})
                return _real(self, path, mime, meta=meta)

            cls.emit_file = emit


def inl(ty: str, value) -> p.ValueDesc:
    return p.ValueDesc(ty=ty, repr=p.ValueReprInline(value=value))


def ffprobe_json(path: Path) -> dict:
    out = subprocess.run([ff.find("ffprobe"), "-v", "error", "-print_format", "json", "-show_format", "-show_streams", "-i", f"file:{path}"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)


def brief(path: Path) -> str:
    d = ffprobe_json(path)
    parts = []
    for s in d["streams"]:
        if s["codec_type"] == "video":
            parts.append(f"video {s['codec_name']} {s['width']}x{s['height']} {s['r_frame_rate']} pix={s.get('pix_fmt')} frames={s.get('nb_frames', '?')}")
        else:
            parts.append(f"audio {s['codec_name']} {s.get('sample_rate')} Hz ch={s.get('channels')} dur={float(s.get('duration', 0)):.3f}s")
    fmt = d["format"]
    return f"{path.name}: {path.stat().st_size} B, format {fmt['format_name']}, duration {float(fmt['duration']):.3f}s; " + "; ".join(parts)


def waveform(paths: list[Path], labels: list[str], out: Path, *, width: int = 1200, row: int = 120) -> None:
    img = Image.new("RGB", (width, len(paths) * (row + 24)), (24, 24, 24))
    d = ImageDraw.Draw(img)
    for i, (path, label) in enumerate(zip(paths, labels)):
        raw = subprocess.run([ff.find("ffmpeg"), *ff.BASE, "-i", f"file:{path}", "-vn", "-ac", "1", "-ar", "8000", "-f", "f32le", "pipe:1"],
                             capture_output=True, check=True).stdout
        a = np.frombuffer(raw, dtype=np.float32)
        dur = len(a) / 8000
        y0 = i * (row + 24) + 24
        d.text((6, y0 - 18), f"{label}: {dur:.2f} s", fill=(235, 235, 235))
        d.rectangle([0, y0, width - 1, y0 + row], outline=(70, 70, 70))
        cols = np.array_split(a, width)
        for x, c in enumerate(cols):
            if len(c):
                h = int(min(np.abs(c).max(), 1.0) * row / 2)
                d.line([(x, y0 + row // 2 - h), (x, y0 + row // 2 + h)], fill=(120, 200, 255))
    img.save(out)


class Gate:
    def __init__(self, out: Path, clip: Path):
        self.out, self.clip = out, clip
        out.mkdir(parents=True, exist_ok=True)
        self.work = out / "files"
        self.work.mkdir(exist_ok=True)
        self.host = SinkHost(PLUGIN_ROOT)
        self.sink = p.SinkCtx(filename_prefix="media", graph_json="{}", manifest_json="{}", output_dir=str(self.work / "saved"))

    def run(self, node: str, **inputs):
        t = time.time()
        r = self.host.run(node, inputs, sink=self.sink if node.startswith("Save") else None)
        print(f"  {node}: {int((time.time() - t) * 1000)} ms")
        return r

    def video(self, path: Path | None = None):
        return SinkHost.file(path or self.clip, "video/*")

    def aud(self, path: Path):
        return SinkHost.file(path, "audio/*")

    @staticmethod
    def img(t: torch.Tensor):
        return lx.ImageValue(t), "Image"

    def extract(self, video: Path, times: list[float], name: str, labels: list[str]) -> None:
        cells = []
        for t in times:
            png = self.work / f"x_{video.stem}_{t}.png"
            subprocess.run([ff.find("ffmpeg"), *ff.BASE, "-y", "-ss", str(t), "-i", f"file:{video}", "-frames:v", "1", f"file:{png}"], check=True)
            cells.append(Image.open(png).convert("RGB"))
        sheet(cells, labels, columns=len(cells), cell=320).save(self.out / name)
        print(f"  wrote {name}")

    # -- sections --

    def load(self) -> None:
        print("== LoadVideo")
        info = ff.probe(self.clip)
        print("  source:", brief(self.clip))
        cases = [
            ("all frames, no range", dict(), 1),
            ("start 24, count 6, nth 1", dict(start_frame=24, frame_count=6), 6),
            ("start 12, count 6, nth 6", dict(start_frame=12, frame_count=6, every_nth=6), 6),
            ("nth 12 + to_width 320", dict(every_nth=12, resize="to_width", width=320), 12),
            ("to_size 200x0 (keeps aspect), nth 36", dict(every_nth=36, resize="to_size", width=200), 4),
            ("force_fps 12, nth 6", dict(force_fps=12.0, every_nth=6), 6),
        ]
        base = dict(file=self.video(), start_frame=0, frame_count=0, every_nth=1, resize="none", width=0, height=0, force_fps=0.0)
        cells, labels = [], []
        for label, over, _ in cases:
            r = self.run("LoadVideo", **{**base, **over}).outputs
            fr = r["frames"].tensor
            adur = ff.probe(Path(r["audio"].path)).duration
            print(f"    [{label}] frames {tuple(fr.shape)} fps {r['fps']:.4f} frame_count {r['frame_count']} {r['width']}x{r['height']} "
                  f"duration {r['duration']:.3f}s has_audio {r['has_audio']} audio {adur:.3f}s")
            print(f"      audio meta {META.get(str(r['audio'].path))}")
            idx = [0, fr.shape[0] // 2, fr.shape[0] - 1] if fr.shape[0] > 2 else list(range(fr.shape[0]))
            for i in dict.fromkeys(idx):
                cells.append(to_pil(fr[i]))
                labels.append(f"{label}: frame {i}/{fr.shape[0]}")
        sheet(cells, labels, columns=3, cell=300).save(self.out / "loadvideo-contact-sheet.png")
        print("  wrote loadvideo-contact-sheet.png")
        # exactness: the kept frames equal the same source frames of the full decode
        full = self.run("LoadVideo", **base).outputs["frames"].tensor
        part = self.run("LoadVideo", **{**base, "start_frame": 12, "frame_count": 6, "every_nth": 6}).outputs["frames"].tensor
        want = full[12::6][:6]
        print(f"  range check: start 12 / nth 6 equals full[12::6]: max abs difference {float((part - want).abs().max()):.2e}")
        silent = self.work / "noaudio.mp4"
        subprocess.run([ff.find("ffmpeg"), *ff.BASE, "-y", "-i", f"file:{self.clip}", "-an", "-c:v", "copy", f"file:{silent}"], check=True)
        r = self.run("LoadVideo", **{**base, "file": self.video(silent), "frame_count": 24}).outputs
        print(f"  no-audio source: has_audio {r['has_audio']}, silent track {brief(Path(r['audio'].path))}")
        try:
            os.environ["LEAXER_MEDIA_MEMORY_MB"] = "50"
            self.run("LoadVideo", **base)
        except Exception as exc:  # noqa: BLE001
            print("  memory guard (limit 50 MB):", SinkHost.why(exc))
        finally:
            os.environ.pop("LEAXER_MEDIA_MEMORY_MB", None)
        try:
            self.run("LoadVideo", **{**base, "start_frame": 5000})
        except Exception as exc:  # noqa: BLE001
            print("  start past the end:", SinkHost.why(exc))

    def save(self) -> None:
        print("== SaveVideo")
        base = dict(file=self.video(), start_frame=0, frame_count=0, every_nth=1, resize="none", width=0, height=0, force_fps=0.0)
        loaded = self.run("LoadVideo", **base).outputs
        saved = []
        for fmt in ("mp4", "webm"):
            for q in (40, 90):
                r = self.run("SaveVideo", frames=self.img(loaded["frames"].tensor), fps=loaded["fps"], audio=self.aud(Path(loaded["audio"].path)),
                             filename_prefix=f"q/{fmt}{q}", format=fmt, quality=q, codec="auto", pixel_format="yuv420p").outputs["file"]
                path = Path(r.path)
                saved.append(path)
                print("   ", brief(path))
                print("    meta:", META.get(str(path)))
                (self.out / f"ffprobe-{fmt}-q{q}.json").write_text(json.dumps(ffprobe_json(path), indent=1))
        for path in saved:
            self.extract(path, [0.5, 3.0, 5.5], f"saved-{path.stem}-frames.png", [f"{path.suffix[1:]} {path.stem} @{t}s" for t in (0.5, 3.0, 5.5)])
        # codecs beyond the default
        for codec, fmt in (("h265", "mp4"), ("av1", "mp4"), ("av1", "webm")):
            fr = loaded["frames"].tensor[:24]
            r = self.run("SaveVideo", frames=self.img(fr), fps=24.0, audio=None, filename_prefix=f"codec/{codec}", format=fmt, quality=80, codec=codec, pixel_format="yuv420p").outputs["file"]
            print("   ", brief(Path(r.path)))
        r = self.run("SaveVideo", frames=self.img(loaded["frames"].tensor[:24]), fps=24.0, audio=None, filename_prefix="codec/yuv444", format="mp4", quality=80, codec="h264", pixel_format="yuv444p").outputs["file"]
        print("   ", brief(Path(r.path)))
        odd = loaded["frames"].tensor[:12, :359, :639]
        r = self.run("SaveVideo", frames=self.img(odd), fps=24.0, audio=None, filename_prefix="odd/size", format="mp4", quality=80, codec="auto", pixel_format="yuv420p").outputs["file"]
        print(f"  odd size 639x359 input ->", brief(Path(r.path)))
        for bad in (dict(format="webm", codec="h264"), dict(format="mp4", codec="vp9")):
            try:
                self.run("SaveVideo", frames=self.img(odd), fps=24.0, audio=None, filename_prefix="x", quality=80, pixel_format="yuv420p", **{"codec": "auto", **bad})
            except Exception as exc:  # noqa: BLE001
                print(f"  {bad}:", SinkHost.why(exc))
        # a prefix escaping the output folder stays inside it
        r = self.run("SaveVideo", frames=self.img(odd), fps=24.0, audio=None, filename_prefix="../../escape/-weird name", format="mp4", quality=80, codec="auto", pixel_format="yuv420p").outputs["file"]
        print("  prefix ../../escape/-weird name ->", Path(r.path).relative_to(self.work / "saved"))

    def audio_sync(self) -> None:
        print("== audio cut to the video length")
        base = dict(file=self.video(), start_frame=0, frame_count=0, every_nth=1, resize="none", width=0, height=0, force_fps=0.0)
        long_audio = self.run("LoadAudio", file=self.aud(self.clip), start=0.0, duration=0.0).outputs["audio"]
        loaded = self.run("LoadVideo", **base).outputs
        frames = loaded["frames"].tensor
        cases = [("3 s of video, 6 s audio (cut)", frames[:72], long_audio), ("3 s of video, audio of the first 1 s (padded)", frames[:72],
                 self.run("LoadAudio", file=self.aud(self.clip), start=0.0, duration=1.0).outputs["audio"])]
        outs = []
        for label, fr, aud in cases:
            r = self.run("SaveVideo", frames=self.img(fr), fps=24.0, audio=aud, filename_prefix="sync/case", format="mp4", quality=70, codec="auto", pixel_format="yuv420p").outputs["file"]
            outs.append(Path(r.path))
            print(f"  {label}: {brief(Path(r.path))}")
        r = self.run("SaveVideo", frames=self.img(frames[:72]), fps=24.0, audio=long_audio, filename_prefix="sync/webm", format="webm", quality=70, codec="auto", pixel_format="yuv420p").outputs["file"]
        outs.append(Path(r.path))
        print("  webm with audio:", brief(Path(r.path)))
        waveform([self.clip, *outs], ["source clip (6 s)", "mp4, 3 s video + 6 s audio", "mp4, 3 s video + 1 s audio", "webm, 3 s video + 6 s audio"], self.out / "audio-waveforms.png")
        print("  wrote audio-waveforms.png")

    def audio_files(self) -> None:
        print("== LoadAudio / SaveAudio / PreviewAudio")
        src = self.aud(self.clip)
        full = self.run("LoadAudio", file=src, start=0.0, duration=0.0).outputs
        print(f"  video file as audio source: rate {full['sample_rate']} ch {full['channels']} duration {full['duration']:.3f}s -> {brief(Path(full['audio'].path))}")
        trimmed = self.run("LoadAudio", file=src, start=1.5, duration=2.0).outputs
        print(f"  trim 1.5 + 2.0: duration {trimmed['duration']:.3f}s -> {brief(Path(trimmed['audio'].path))}; meta {META.get(str(trimmed['audio'].path))}")
        tail = self.run("LoadAudio", file=self.aud(Path(trimmed["audio"].path)), start=1.0, duration=0.0).outputs
        print(f"  trim of the trimmed file from 1.0: duration {tail['duration']:.3f}s")
        wav = self.run("SaveAudio", audio=trimmed["audio"], filename_prefix="aud/t", format="wav", quality=80).outputs["file"]
        untrimmed = self.run("LoadAudio", file=self.aud(Path(wav.path)), start=0.0, duration=0.0).outputs["audio"]
        print(f"  untrimmed wav is passed on as is: {untrimmed.path == wav.path}, meta {META.get(str(untrimmed.path))}")
        paths = []
        for fmt, q in (("flac", 80), ("wav", 80), ("mp3", 40), ("mp3", 95), ("opus", 40), ("opus", 95)):
            r = self.run("SaveAudio", audio=trimmed["audio"], filename_prefix=f"aud/{fmt}{q}", format=fmt, quality=q).outputs["file"]
            paths.append(Path(r.path))
            print("   ", brief(Path(r.path)), "| mime", META[str(r.path)].get("mime"))
        for suffix, fmt in ((".wav", "wav"), (".mp3", "mp3"), (".opus", "opus"), (".m4a", "aac")):
            f = self.work / f"pv{suffix}"
            args = ["-c:a", "aac"] if fmt == "aac" else []
            subprocess.run([ff.find("ffmpeg"), *ff.BASE, "-y", "-i", f"file:{self.clip}", "-vn", *args, f"file:{f}"], check=True)
            r = self.run("PreviewAudio", audio=self.aud(f)).outputs["file"]
            print(f"  PreviewAudio {suffix} -> {Path(r.path).suffix} ({META[str(r.path)].get('mime')}, copied: {Path(r.path).read_bytes() == f.read_bytes()})")
        waveform([self.clip, Path(trimmed["audio"].path), *paths[2:3], *paths[4:5]], ["source", "trim 1.5 + 2.0 (flac)", "mp3 q40", "opus q40"], self.out / "audio-trim-waveforms.png")

    def preview(self) -> None:
        print("== PreviewVideo")
        base = dict(file=self.video(), start_frame=0, frame_count=48, every_nth=1, resize="none", width=0, height=0, force_fps=0.0)
        loaded = self.run("LoadVideo", **base).outputs
        r = self.run("PreviewVideo", frames=self.img(loaded["frames"].tensor), fps=loaded["fps"], audio=loaded["audio"]).outputs["file"]
        print("   ", brief(Path(r.path)))
        meta = META[str(r.path)]
        print("    meta:", meta)
        Image.open(meta["poster"]).save(self.out / "preview-poster.png")
        print("  poster size", Image.open(meta["poster"]).size)

    def missing(self) -> None:
        print("== no ffmpeg: PATH emptied, LEAXER_FFMPEG / LEAXER_FFPROBE unset")
        env = {k: v for k, v in os.environ.items() if k not in ("LEAXER_FFMPEG", "LEAXER_FFPROBE")} | {"PATH": "", "CUDA_VISIBLE_DEVICES": ""}
        code = (
            "import sys; sys.path.insert(0, %r)\n"
            "from pathlib import Path\nimport leaxer_media.gate as g\n"
            "gate = g.Gate(Path(%r), Path(%r))\n"
            "base = dict(file=gate.video(), start_frame=0, frame_count=0, every_nth=1, resize='none', width=0, height=0, force_fps=0.0)\n"
            "for node, kw in (('LoadVideo', base), ('LoadAudio', dict(file=gate.aud(gate.clip), start=0.0, duration=0.0))):\n"
            "    try:\n        gate.run(node, **kw)\n    except Exception as exc:\n        print(node, '->', g.SinkHost.why(exc))\n"
        ) % (str(PLUGIN_ROOT / "src"), str(self.out / "missing-run"), str(self.clip))
        r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        print(r.stdout.strip() or r.stderr[-1500:])
        only_probe = self.work / "only-ffprobe"
        only_probe.mkdir(exist_ok=True)
        (only_probe / "ffprobe").unlink(missing_ok=True)
        (only_probe / "ffprobe").symlink_to(ff.find("ffprobe"))
        for note, extra in (("PATH holds only ffprobe", {}), ("PATH holds only ffprobe, LEAXER_FFMPEG points at a missing file", {"LEAXER_FFMPEG": str(self.work / "no-such-ffmpeg")})):
            r = subprocess.run([sys.executable, "-c", code], env=dict(env) | {"PATH": str(only_probe)} | extra, capture_output=True, text=True)
            print(f"  {note}:\n" + (r.stdout.strip() or r.stderr[-1500:]))

    def cancel(self) -> None:
        print("== cancelled long encode")

        def children() -> list[str]:
            out = subprocess.run(["ps", "--ppid", str(os.getpid()), "-o", "pid,etime,args"], capture_output=True, text=True).stdout
            return [line for line in out.splitlines()[1:] if "ffmpeg" in line]

        print("  ffmpeg children before:", children() or "none")
        rng = np.random.default_rng(1)
        noise = torch.from_numpy(rng.random((8, 1080, 1920, 3), dtype=np.float32)).repeat(100, 1, 1, 1)  # 800 frames of 1080p noise
        node = self.host.nodes["SaveVideo"]
        inputs = {"frames": self.host.resident(lx.ImageValue(noise), "Image"), "fps": inl("Float", 24.0),
                  "filename_prefix": inl("String", "cancel/long"), "format": inl("String", "mp4"),
                  "quality": inl("Int", 100), "codec": inl("String", "h265"),
                  "pixel_format": inl("String", "yuv420p")}
        import dataclasses

        execute = p.Execute(task=900, job="gate", node_path="SaveVideo", node_type=node.node_type, entry=node.entry, inputs=inputs, want=["file"],
                            preview=p.PreviewSpec(enabled=False, max_side=256, min_interval_ms=0), sink=self.sink)
        self.host._sent.clear()
        cancel = threading.Event()
        result: dict = {}

        def go() -> None:
            self.host.executor.run(dataclasses.replace(execute), cancel)
            result["end"] = self.host._sent[-1]

        t = threading.Thread(target=go)
        t0 = time.time()
        t.start()
        time.sleep(4)
        print(f"  after 4 s, ffmpeg children:", children())
        cancel.set()
        t.join(30)
        print(f"  cancel acknowledged after {time.time() - t0 - 4:.2f} s; result: {type(result.get('end')).__name__} {getattr(result.get('end'), 'kind', '')}")
        time.sleep(0.3)
        print("  ffmpeg children after:", children() or "none")
        left = sorted((self.work / "saved" / "cancel").glob("*")) if (self.work / "saved" / "cancel").exists() else []
        print("  partial files left in the output folder:", [f.name for f in left] or "none")


SECTIONS = ["load", "save", "audio_sync", "audio_files", "preview", "missing", "cancel"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--section", choices=SECTIONS)
    args = ap.parse_args()
    _record_meta()
    gate = Gate(args.out, args.clip)
    for name in [args.section] if args.section else SECTIONS:
        getattr(gate, name)()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
