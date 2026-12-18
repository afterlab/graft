"""Before and after checks for the restoration pre-pass and perspective nodes, run through the engine.

Each check makes a clip or a picture with exactly one fault (fixed seeds, drawn here: nothing is downloaded), builds a graph
(Load video or Load image, the node, a save node), runs it with `graft run`, and measures the saved frames against what the fault
was made from. Numbers go to results.json and results.md; pictures (before above, after below) go to the output folder.

    python cleanup_check.py --graft <path to the graft binary> --out <folder> [--only name,name]
    python cleanup_check.py --make-examples <folder>     # the small inputs of the two example graphs

Needs numpy, opencv-python and Pillow (the packs' environment has them) and ffmpeg on PATH.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, FPS = 320, 180, 25


# ----------------------------------------------------------------------------------------------------------- scenes
def _canvas(w: int, h: int, seed: int = 7) -> np.ndarray:
    """A static textured picture with edges at every scale, w x h x 3 floats in 0..1."""
    rng = np.random.default_rng(seed)
    low = cv2.resize(rng.random((6, 9, 3)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    img = 0.25 + 0.5 * low
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img += 0.06 * np.sin(xx / 3.1)[..., None] * np.sin(yy / 4.7)[..., None]
    for _ in range(70):
        x0, y0 = int(rng.integers(0, w - 20)), int(rng.integers(0, h - 20))
        x1, y1 = x0 + int(rng.integers(8, 60)), y0 + int(rng.integers(8, 40))
        cv2.rectangle(img, (x0, y0), (x1, y1), tuple(float(c) for c in rng.random(3) * 0.8 + 0.1), -1 if rng.random() < 0.5 else 1)
    return np.clip(img, 0.04, 0.97)


BIG = _canvas(W + 200, H + 80)


def scene(t: float, dx: float = 0.0, dy: float = 0.0, objects: bool = True) -> np.ndarray:
    """The picture at time t (frames): the canvas seen through a window at (dx, dy), with bars and a disc moving across."""
    m = np.float32([[1, 0, -(100 + dx)], [0, 1, -(40 + dy)]])
    img = cv2.warpAffine(BIG, m, (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT).copy()
    if objects:
        x = (20 + 8.0 * t) % (W + 60) - 30
        cv2.rectangle(img, (int(x), 40), (int(x) + 36, 130), (0.95, 0.9, 0.2), -1, cv2.LINE_AA, 0)
        cv2.rectangle(img, (int(x) + 36, 70), (int(x) + 50, 100), (0.1, 0.1, 0.1), -1, cv2.LINE_AA, 0)
        cv2.circle(img, (int((W - x * 0.7) % W), 150), 14, (0.2, 0.8, 0.95), -1, cv2.LINE_AA)
    return np.clip(img, 0, 1)


def luma(f: np.ndarray) -> np.ndarray:
    return f[..., 0] * 0.299 + f[..., 1] * 0.587 + f[..., 2] * 0.114


def write_clip(frames: list[np.ndarray], path: Path, crf: int | None = None) -> None:
    """Frames to a clip: lossless H.264 (4:4:4) for the checks, a small lossy 4:2:0 file for an example."""
    tmp = path.with_suffix(".frames")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for i, f in enumerate(frames):
        Image.fromarray((np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8)).save(tmp / f"f{i:04d}.png")
    codec = ["-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p"] if crf is None else ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-preset", "slow"]
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-framerate", str(FPS), "-i", str(tmp / "f%04d.png"), *codec, str(path)], check=True)
    shutil.rmtree(tmp)


def save_image(img: np.ndarray, path: Path, quality: int | None = None) -> None:
    im = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    im.save(path, quality=quality) if quality else im.save(path)


# ---------------------------------------------------------------------------------------------------------- faults
def fault_comb(n: int = 12) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Interlaced: the even lines are time t, the odd lines half a frame later; the objects move 8 px a frame."""
    clean, bad = [], []
    for t in range(n):
        a, b = scene(t), scene(t + 0.5)
        woven = a.copy()
        woven[1::2] = b[1::2]
        clean.append(a)
        bad.append(woven)
    return clean, bad


def fault_grain(n: int = 12, sigma: float = 0.04) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(3)
    clean = [scene(t, dx=0.4 * t, objects=False) for t in range(n)]
    return clean, [np.clip(c + rng.normal(0, sigma, c.shape).astype(np.float32), 0, 1) for c in clean]


def fault_flicker(n: int = 24) -> tuple[list[np.ndarray], list[np.ndarray]]:
    rng = np.random.default_rng(5)
    clean = [scene(t, dx=0.3 * t) for t in range(n)]
    gains = rng.uniform(0.72, 1.25, n)
    return clean, [np.clip(c * g, 0, 1) for c, g in zip(clean, gains)]


def fault_shake(n: int = 30) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """A static scene seen through a window that jumps by up to 9 px in x and y every frame, on top of a slow pan."""
    rng = np.random.default_rng(11)
    clean = [scene(0, dx=0.5 * t, dy=0, objects=False) for t in range(n)]
    jump = rng.uniform(-9, 9, (n, 2))
    return clean, [scene(0, dx=0.5 * t + jx, dy=jy, objects=False) for t, (jx, jy) in enumerate(jump)]


BAR = 40
CONTENT_H = 240


def fault_letterbox(n: int = 8) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """A 320x240 picture with a black bar of 40 rows above and below it (a little sensor noise in the bars)."""
    rng = np.random.default_rng(9)
    clean, bad = [], []
    for t in range(n):
        m = np.float32([[1, 0, -100], [0, 1, -40]])
        c = cv2.warpAffine(_canvas(W + 200, CONTENT_H + 80), m, (W, CONTENT_H), borderMode=cv2.BORDER_REFLECT)
        cv2.circle(c, (int(40 + 20 * t), 120), 22, (0.9, 0.9, 0.3), -1, cv2.LINE_AA)
        bars = np.clip(rng.normal(0.012, 0.01, (BAR, W, 3)), 0, 0.04).astype(np.float32)
        clean.append(c)
        bad.append(np.concatenate([bars, c, np.clip(rng.normal(0.012, 0.01, (BAR, W, 3)), 0, 0.04).astype(np.float32)]))
    return clean, bad


def _page() -> np.ndarray:
    """A page 640x880: heading, text lines, a figure and a table, drawn here."""
    img = Image.new("RGB", (640, 880), (250, 248, 242))
    d = ImageDraw.Draw(img)
    try:
        big, body = ImageFont.load_default(size=40), ImageFont.load_default(size=22)
    except TypeError:
        big = body = ImageFont.load_default()
    d.rectangle((14, 14, 625, 865), outline=(40, 40, 40), width=3)
    d.text((48, 50), "Field notes", fill=(20, 20, 60), font=big)
    words = "the quick brown fox jumps over the lazy dog while a page is photographed at an angle".split()
    for i in range(14):
        line = " ".join(words[(i * 3 + k) % len(words)] for k in range(7))
        d.text((48, 130 + 28 * i), line, fill=(30, 30, 30), font=body)
    d.rectangle((48, 540, 300, 700), fill=(200, 60, 50))
    d.ellipse((330, 540, 580, 700), fill=(50, 90, 200))
    for r in range(4):
        for c in range(4):
            d.rectangle((48 + c * 133, 730 + r * 30, 48 + c * 133 + 125, 730 + r * 30 + 24), outline=(60, 60, 60), width=2)
    return np.asarray(img, dtype=np.float32) / 255.0


PHOTO = (1280, 960)
def _camera_quad(f: float = 1100.0) -> list[tuple[float, float]]:
    """Where the corners of a 0.30 m x 0.4125 m page land in a 1280x960 photo taken with a pinhole camera (focal length f px, centred),
    the page tilted back 38 degrees, turned 16 and rolled 5, 0.62 m away: top-left, top-right, bottom-right, bottom-left as fractions."""
    a, b, c = np.radians([-38.0, 16.0, 5.0])
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    pts = np.array([[-0.15, -0.20625, 0], [0.15, -0.20625, 0], [0.15, 0.20625, 0], [-0.15, 0.20625, 0]])
    p = (rz @ ry @ rx @ pts.T).T + np.array([0.0, 0.0, 0.62])
    return [(float((f * x / z + 640) / 1280), float((f * y / z + 480) / 960)) for x, y, z in p]


PAGE_QUAD = _camera_quad()


def fault_page() -> tuple[np.ndarray, np.ndarray]:
    """The page lying on a desk, photographed at an angle: (the page itself, the photograph)."""
    page = _page()
    rng = np.random.default_rng(13)
    desk = cv2.resize(rng.random((24, 32, 3)).astype(np.float32) * 0.25 + np.float32([0.30, 0.20, 0.12]), PHOTO, interpolation=cv2.INTER_CUBIC)
    desk *= (0.8 + 0.4 * np.linspace(0, 1, PHOTO[0], dtype=np.float32))[None, :, None]
    quad = np.float32([(x * PHOTO[0], y * PHOTO[1]) for x, y in PAGE_QUAD])
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [640, 0], [640, 880], [0, 880]]), quad)
    warped = cv2.warpPerspective(page, m, PHOTO, flags=cv2.INTER_CUBIC)
    mask = cv2.warpPerspective(np.ones((880, 640), np.float32), m, PHOTO, flags=cv2.INTER_LINEAR)[..., None]
    shade = (0.85 + 0.15 * np.linspace(1, 0, PHOTO[1], dtype=np.float32))[:, None, None]
    return page, np.clip(desk * (1 - mask) + warped * shade * mask, 0, 1)


KS_W, KS_H, KS_V = 480, 640, 0.09  # frame size, and the inset of the top edge of the true picture, per side, as a fraction of the width


def fault_keystone() -> tuple[np.ndarray, np.ndarray]:
    """A facade (windows in a grid) seen from below: its vertical lines lean in toward the top. Returns (the facade as it is, the photo).

    The photo is the facade plane seen through a homography whose side edges are the leaning lines; the facade is the rectangle
    those edges enclose, KS_W x KS_H, so a perfect correction gives it back."""
    margin = 240
    plane = np.full((KS_H + 2 * margin, KS_W + 2 * margin, 3), (0.62, 0.58, 0.52), np.float32)
    rng = np.random.default_rng(17)
    for r in range(-2, 9):
        for c in range(-2, 7):
            x0, y0 = margin + 20 + c * 76, margin + 16 + r * 80
            shade = 0.15 + 0.35 * rng.random()
            cv2.rectangle(plane, (x0, y0), (x0 + 50, y0 + 58), (shade, shade * 1.1, shade * 1.4), -1)
            cv2.rectangle(plane, (x0, y0), (x0 + 50, y0 + 58), (0.9, 0.9, 0.88), 3)
            cv2.line(plane, (x0 + 25, y0), (x0 + 25, y0 + 58), (0.9, 0.9, 0.88), 2)
    v = KS_V * KS_W
    # the facade corners as they stand in the photo, and in the plane
    in_photo = np.float32([[v, 0], [KS_W - v, 0], [KS_W, KS_H], [0, KS_H]])
    in_plane = np.float32([[margin, margin], [margin + KS_W, margin], [margin + KS_W, margin + KS_H], [margin, margin + KS_H]])
    m = cv2.getPerspectiveTransform(in_photo, in_plane)  # photo pixel -> plane pixel
    photo = cv2.warpPerspective(plane, m, (KS_W, KS_H), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    truth = plane[margin:margin + KS_H, margin:margin + KS_W]
    return truth, photo


# --------------------------------------------------------------------------------------------------------- measures
def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a - b) ** 2))
    return 99.0 if mse <= 1e-12 else float(10 * np.log10(1.0 / mse))


def comb_score(frames: list[np.ndarray]) -> float:
    """How much each line differs from the mean of the two beside it (a comb makes this large), mean over frames."""
    s = []
    for f in frames:
        y = luma(f)
        s.append(float(np.mean(np.abs(y[1:-1] - 0.5 * (y[:-2] + y[2:])))))
    return float(np.mean(s))


def mae(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    return float(np.mean([np.mean(np.abs(x - y)) for x, y in zip(a, b)]))


def rmse(a: list[np.ndarray], b: list[np.ndarray]) -> float:
    return float(np.sqrt(np.mean([np.mean((x - y) ** 2) for x, y in zip(a, b)])))


def brightness_spread(frames: list[np.ndarray]) -> float:
    """Standard deviation of the frame means (flicker), relative to their mean."""
    m = np.array([luma(f).mean() for f in frames])
    return float(m.std() / m.mean())


def path_jitter(frames: list[np.ndarray], margin: int = 24) -> tuple[float, float]:
    """Camera jitter in px: the frame-to-frame shifts (phase correlation on the middle of the frames) are summed to a path; the jitter is
    the RMS distance of that path from its own moving average over 9 frames. Also the mean absolute shift between frames."""
    g = [luma(f)[margin:-margin, margin:-margin].astype(np.float32) for f in frames]
    win = cv2.createHanningWindow((g[0].shape[1], g[0].shape[0]), cv2.CV_32F)
    steps = np.array([cv2.phaseCorrelate(a, b, win)[0] for a, b in zip(g[:-1], g[1:])], dtype=np.float64)
    path = np.vstack([[0, 0], np.cumsum(steps, axis=0)])
    kernel = np.ones(9) / 9
    smooth = np.stack([np.convolve(np.pad(path[:, i], 4, mode="edge"), kernel, mode="valid") for i in range(2)], axis=1)
    return float(np.sqrt(np.mean((path - smooth) ** 2) * 2)), float(np.mean(np.hypot(steps[:, 0], steps[:, 1])))


def lean(img: np.ndarray) -> float:
    """Mean angle in degrees from vertical of the long near-vertical lines (weighted by length)."""
    g = (luma(img) * 255).astype(np.uint8)
    lines = cv2.HoughLinesP(cv2.Canny(g, 40, 120), 1, np.pi / 720, 40, minLineLength=45, maxLineGap=4)
    angles, weights = [], []
    for x0, y0, x1, y1 in (lines.reshape(-1, 4) if lines is not None else []):
        a = np.degrees(np.arctan2(x1 - x0, y1 - y0))
        a = (a + 90) % 180 - 90
        if abs(a) < 20:
            angles.append(abs(a))
            weights.append(np.hypot(x1 - x0, y1 - y0))
    return float(np.average(angles, weights=weights)) if angles else float("nan")


# ----------------------------------------------------------------------------------------------------------- engine
def graph_for(kind: str, source: Path, node: dict | None, prefix: str) -> dict:
    """Load the source, run `node` ({id, inputs}) on it when given, save: as a graph the engine runs."""
    nodes: dict = {}
    pack = "graft.restore@1.0"
    if kind == "video":
        nodes["n_load"] = {"type": "graft.media@1.0/LoadVideo", "inputs": {"file": {"value": {"path": str(source)}}}}
        last, port, fps = "n_load", "frames", {"from": "n_load:fps"}
    else:
        nodes["n_load"] = {"type": "graft.core@1.0/LoadImage", "inputs": {"file": {"value": {"path": str(source)}}}}
        last, port, fps = "n_load", "image", None
    if node:
        inputs = {k: ({"value": v} if not isinstance(v, dict) else v) for k, v in node["inputs"].items()}
        inputs[node["in"]] = {"from": f"{last}:{port}"}
        if node.get("wire_fps"):
            inputs["fps"] = fps
        nodes["n_node"] = {"type": f"{pack}/{node['id']}", "inputs": inputs}
        last, port = "n_node", node.get("out", "frames" if kind == "video" else "image")
    if kind == "video":
        nodes["n_save"] = {"type": "graft.media@1.0/SaveImageSequence", "inputs": {"images": {"from": f"{last}:{port}"}, "filename_prefix": {"value": prefix}}}
    else:
        nodes["n_save"] = {"type": "graft.core@1.0/SaveImage", "inputs": {"images": {"from": f"{last}:{port}"}, "filename_prefix": {"value": prefix}, "format": {"value": "png"}}}
    return {"format": "graft.graph", "version": 1, "id": "0193d2f0-7a31-7c44-9a10-1f2e3d4c5c01", "meta": {"title": prefix},
            "requires": {"plugins": {"graft.core": "^0.1", "graft.media": "^0.1", "graft.restore": "^0.1"}}, "nodes": nodes}


def run_graph(graft: str, graph: dict, folder: Path, env: dict | None = None) -> list[np.ndarray]:
    """Runs the graph with the engine (`graft run`); returns the saved frames as floats."""
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    path = folder / "graph.graft"
    path.write_text(json.dumps(graph, indent=2))
    out = folder / "out"
    done = subprocess.run([graft, "run", str(path), "--headless", "--out", str(out)], capture_output=True, text=True, env={**os.environ, **(env or {})})
    if done.returncode != 0:
        raise SystemExit(f"graft run failed for {path}:\n{done.stdout[-3000:]}\n{done.stderr[-3000:]}")
    files = sorted(p for p in out.rglob("*.png"))
    return [np.asarray(Image.open(p).convert("RGB"), dtype=np.float32) / 255.0 for p in files]


def sheet(rows: list[tuple[str, list[np.ndarray]]], path: Path, zoom: tuple[int, int, int, int] | None = None, scale: float = 1.0) -> None:
    """Pictures side by side: one row per entry (its label on the left), the frames of that row across."""
    label_w, pad = 90, 6
    cells = []
    for _, frames in rows:
        row = []
        for f in frames:
            if zoom:
                x0, y0, x1, y1 = zoom
                f = f[y0:y1, x0:x1]
            im = Image.fromarray((np.clip(f, 0, 1) * 255 + 0.5).astype(np.uint8))
            if scale != 1.0:
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.NEAREST if zoom else Image.LANCZOS)
            row.append(im)
        cells.append(row)
    cw, ch = max(i.width for r in cells for i in r), max(i.height for r in cells for i in r)
    cols = max(len(r) for r in cells)
    sheet_img = Image.new("RGB", (label_w + cols * (cw + pad), len(cells) * (ch + pad)), (30, 30, 30))
    d = ImageDraw.Draw(sheet_img)
    for ri, ((label, _), row) in enumerate(zip(rows, cells)):
        d.text((6, ri * (ch + pad) + 6), label, fill=(255, 255, 255))
        for ci, im in enumerate(row):
            sheet_img.paste(im, (label_w + ci * (cw + pad), ri * (ch + pad)))
    sheet_img.save(path)


# ------------------------------------------------------------------------------------------------------------ checks
class Ctx:
    def __init__(self, graft: str, out: Path):
        self.graft, self.out, self.rows = graft, out, []

    def video(self, name: str, bad: list[np.ndarray], node: dict, env: dict | None = None, sub: str | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
        folder = self.out / (sub or name)
        folder.mkdir(parents=True, exist_ok=True)
        src = folder / "fault.mp4"
        write_clip(bad, src)
        before = run_graph(self.graft, graph_for("video", src, None, "before"), folder / "before")
        after = run_graph(self.graft, graph_for("video", src, node, "after"), folder / "after", env)
        return before, after

    def image(self, name: str, bad: np.ndarray, node: dict) -> tuple[np.ndarray, np.ndarray]:
        folder = self.out / name
        folder.mkdir(parents=True, exist_ok=True)
        src = folder / "fault.png"
        save_image(bad, src)
        before = run_graph(self.graft, graph_for("image", src, None, "before"), folder / "before")[0]
        after = run_graph(self.graft, graph_for("image", src, node, "after"), folder / "after")[0]
        return before, after

    def add(self, name: str, node: str, fault: str, measures: dict, verdict: str) -> None:
        self.rows.append({"check": name, "node": node, "fault": fault, **measures, "verdict": verdict})
        print(name, json.dumps(measures), verdict, flush=True)


def check_deinterlace(c: Ctx) -> None:
    clean, bad = fault_comb()
    before, after = c.video("deinterlace", bad, {"id": "Deinterlace", "in": "frames", "inputs": {}, "wire_fps": True})
    m = {"comb_score_before": comb_score(before), "comb_score_after": comb_score(after), "comb_score_clean": comb_score(clean),
         "mae_vs_clean_before": mae(before, clean), "mae_vs_clean_after": mae(after, clean), "frames": f"{len(before)} -> {len(after)}"}
    excess = lambda s: s - m["comb_score_clean"]  # noqa: E731 - what a picture without a comb scores anyway is not a comb
    ok = excess(m["comb_score_after"]) < 0.25 * excess(m["comb_score_before"]) and m["mae_vs_clean_after"] < 0.7 * m["mae_vs_clean_before"] and len(after) == len(before)
    c.add("combing", "Deinterlace (bwdif)", "even and odd lines from different times; objects move 8 px per frame", m, "fixed" if ok else "NOT FIXED")
    sheet([("before", [before[4]]), ("after", [after[4]]), ("clean", [clean[4]])], c.out / "deinterlace" / "sheet.png", zoom=(0, 30, 160, 140), scale=4)


def check_denoise(c: Ctx) -> None:
    clean, bad = fault_grain()
    out = {}
    for method in ("hqdn3d", "atadenoise", "nlmeans"):
        before, after = c.video("denoise", bad, {"id": "TemporalDenoise", "in": "frames", "inputs": {"method": method}}, sub=f"denoise-{method}")
        out[method] = (before, after)
    before = out["hqdn3d"][0]
    m = {"rmse_before": rmse(before, clean), "psnr_before_db": float(np.mean([psnr(a, b) for a, b in zip(before, clean)]))}
    for method, (_, after) in out.items():
        m[f"rmse_after_{method}"] = rmse(after, clean)
        m[f"psnr_after_{method}_db"] = float(np.mean([psnr(a, b) for a, b in zip(after, clean)]))
    # heavy grain (sigma 0.07, 18 levels of 255) needs the top of the strength scale
    heavy_clean, heavy_bad = fault_grain(sigma=0.07)
    hb, ha = c.video("denoise", heavy_bad, {"id": "TemporalDenoise", "in": "frames", "inputs": {"method": "hqdn3d", "strength": 1.0}}, sub="denoise-heavy")
    m["heavy_rmse_before"], m["heavy_rmse_after_hqdn3d_strength_1"] = rmse(hb, heavy_clean), rmse(ha, heavy_clean)
    ok = all(m[f"rmse_after_{k}"] < 0.8 * m["rmse_before"] for k in out) and m["heavy_rmse_after_hqdn3d_strength_1"] < 0.6 * m["heavy_rmse_before"]
    c.add("grain", "Denoise (video), default strength 0.4", "gaussian noise, sigma 0.04 (10 levels of 255) on every frame, different on each; and sigma 0.07 at strength 1", m, "fixed" if ok else "NOT FIXED")
    sheet([("before", [before[6]]), ("hqdn3d", [out["hqdn3d"][1][6]]), ("atadenoise", [out["atadenoise"][1][6]]), ("nlmeans", [out["nlmeans"][1][6]]), ("clean", [clean[6]])],
          c.out / "denoise-hqdn3d" / "sheet.png", zoom=(60, 30, 220, 130), scale=3)


def check_deflicker(c: Ctx) -> None:
    clean, bad = fault_flicker()
    before, after = c.video("deflicker", bad, {"id": "Deflicker", "in": "frames", "inputs": {}})
    m = {"brightness_spread_before": brightness_spread(before), "brightness_spread_after": brightness_spread(after), "brightness_spread_clean": brightness_spread(clean),
         "rmse_vs_clean_before": rmse(before, clean), "rmse_vs_clean_after": rmse(after, clean)}
    ok = m["brightness_spread_after"] < 0.35 * m["brightness_spread_before"] and m["rmse_vs_clean_after"] < 0.7 * m["rmse_vs_clean_before"]
    c.add("flicker", "Deflicker (window 15, am)", "every frame multiplied by a gain of 0.72 to 1.25", m, "fixed" if ok else "NOT FIXED")
    sheet([("before", [before[i] for i in range(4)]), ("after", [after[i] for i in range(4)])], c.out / "deflicker" / "sheet.png", scale=0.6)


def check_stabilize(c: Ctx) -> None:
    clean, bad = fault_shake()
    jb, sb = path_jitter(bad)
    for label, env in (("vidstab", None), ("deshake fallback", "nofilter")):
        e = None
        if env:
            wrapper = c.out / "ffmpeg-without-vidstab"
            wrapper.write_text('#!/bin/sh\nif [ "$1 $2" = "-hide_banner -filters" ]; then ffmpeg "$@" | grep -v vidstab; else exec ffmpeg "$@"; fi\n')
            wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
            e = {"GRAFT_FFMPEG": str(wrapper)}
        sub = "stabilize-" + label.split()[0]
        before, after = c.video("stabilize", bad, {"id": "Stabilize", "in": "frames", "inputs": {}}, env=e, sub=sub)
        ja, sa = path_jitter(after)
        m = {"jitter_px_before": jb, "jitter_px_after": ja, "mean_shift_px_before": sb, "mean_shift_px_after": sa, "frames": f"{len(before)} -> {len(after)}"}
        factor = 0.5
        c.add("shake (" + label + ")", "Stabilize", "window jumps up to 9 px in x and y between frames, over a slow pan", m, "fixed" if ja < factor * jb else "NOT FIXED")
        sheet([("before", [before[i] for i in (3, 4, 5)]), ("after", [after[i] for i in (3, 4, 5)])], c.out / sub / "sheet.png", scale=0.8)


def check_letterbox(c: Ctx) -> None:
    clean, bad = fault_letterbox()
    before, after = c.video("letterbox", bad, {"id": "DetectCropBars", "in": "frames", "inputs": {}})
    ok_size = bool(after) and after[0].shape[:2] == (CONTENT_H, W)
    m = {"size_before": f"{before[0].shape[1]}x{before[0].shape[0]}", "size_after": f"{after[0].shape[1]}x{after[0].shape[0]}", "size_true": f"{W}x{CONTENT_H}",
         "black_rows_before": 2 * BAR, "black_rows_after": int(sum(luma(after[0])[r].max() < 0.06 for r in range(after[0].shape[0]))),
         "mae_vs_picture_after": mae(after, clean) if ok_size else float("nan")}
    c.add("letterbox", "Detect crop bars", "black bars of 40 rows above and below a 320x240 picture", m, "fixed" if ok_size and m["mae_vs_picture_after"] < 0.01 else "NOT FIXED")
    sheet([("before", [before[3]]), ("after", [after[3]])], c.out / "letterbox" / "sheet.png", scale=1.0)


def check_page(c: Ctx) -> None:
    page, photo = fault_page()
    corners = {f"{p}_{a}": v for p, (x, y) in zip(("tl", "tr", "br", "bl"), PAGE_QUAD) for a, v in (("x", x), ("y", y))}
    before, after = c.image("page", photo, {"id": "PerspectiveCorrect", "in": "image", "inputs": {**corners, "size": "auto"}, "out": "image"})
    ah, aw = after.shape[:2]
    resized = cv2.resize(after, (640, 880), interpolation=cv2.INTER_AREA)
    quad = np.float32([(x * PHOTO[0], y * PHOTO[1]) for x, y in PAGE_QUAD])
    naive = cv2.warpPerspective(photo, cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [640, 0], [640, 880], [0, 880]])), (640, 880))  # the cv2 reference
    box = cv2.resize(photo[int(quad[:, 1].min()):int(quad[:, 1].max()), int(quad[:, 0].min()):int(quad[:, 0].max())], (640, 880), interpolation=cv2.INTER_AREA)
    m = {"mae_before_crop_of_the_photo": float(np.mean(np.abs(box - page))), "mae_after": float(np.mean(np.abs(resized - page))),
         "mae_opencv_reference": float(np.mean(np.abs(naive - page))), "size_after": f"{aw}x{ah}", "aspect_after": round(aw / ah, 3), "aspect_true": round(640 / 880, 3)}
    ok = (m["mae_after"] < 0.4 * m["mae_before_crop_of_the_photo"] and m["mae_after"] < 1.5 * m["mae_opencv_reference"] + 0.01
          and abs(m["aspect_after"] - m["aspect_true"]) < 0.02)
    c.add("photographed page", "Perspective correct (true corners, auto size)", "page tilted back 38 degrees and turned 16, photographed with a pinhole camera, 1280x960 on a desk", m, "fixed" if ok else "NOT FIXED")
    sheet([("photo", [before]), ("corrected", [after])], c.out / "page" / "sheet.png", scale=0.6)


def check_keystone(c: Ctx) -> None:
    truth, photo = fault_keystone()
    # the inset v of the node is vertical * 0.25 * width per side: the facade's own inset is KS_V * width
    vertical = KS_V / 0.25
    before, after = c.image("keystone", photo, {"id": "Keystone", "in": "image", "inputs": {"vertical": vertical, "horizontal": 0.0}, "out": "image"})
    m = {"lean_deg_before": lean(before), "lean_deg_after": lean(after), "lean_deg_truth": lean(truth),
         "mae_vs_facade_before": float(np.mean(np.abs(before - truth))), "mae_vs_facade_after": float(np.mean(np.abs(after - truth)))}
    ok = m["lean_deg_after"] < 0.3 * m["lean_deg_before"] and m["mae_vs_facade_after"] < 0.5 * m["mae_vs_facade_before"]
    c.add("keystone", f"Keystone (vertical {vertical:.2f})", "facade seen from below, vertical lines lean in toward the top", m, "fixed" if ok else "NOT FIXED")
    sheet([("photo", [before]), ("corrected", [after]), ("facade", [truth])], c.out / "keystone" / "sheet.png", scale=0.7)


CHECKS = {"deinterlace": check_deinterlace, "denoise": check_denoise, "deflicker": check_deflicker, "stabilize": check_stabilize,
          "letterbox": check_letterbox, "page": check_page, "keystone": check_keystone}


def table(rows: list[dict]) -> str:
    lines = ["| check | node | fault made | numbers (before and after) | verdict |", "|---|---|---|---|---|"]
    for r in rows:
        keys = [k for k in r if k not in ("check", "node", "fault", "verdict")]
        text = "<br>".join(f"{k}: {r[k]:.4g}" if isinstance(r[k], float) else f"{k}: {r[k]}" for k in keys)
        lines.append(f"| {r['check']} | {r['node']} | {r['fault']} | {text} | {r['verdict']} |")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------------------- examples
def make_examples(folder: Path) -> None:
    """The inputs of the two example graphs (video-cleanup.graft, perspective-correct.graft): a small clip that has every fault at once, a photographed page and a leaning facade."""
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(21)
    frames = []
    gains = rng.uniform(0.8, 1.2, 24)
    for t in range(24):
        jx, jy = rng.uniform(-6, 6, 2)
        a, b = scene(t, 0.4 * t + jx, jy), scene(t + 0.5, 0.4 * t + jx, jy)
        a[1::2] = b[1::2]
        a = np.clip(a * gains[t] + rng.normal(0, 0.035, a.shape).astype(np.float32), 0, 1)
        bar = np.zeros((24, W, 3), np.float32)
        frames.append(np.concatenate([bar, a, bar]))
    write_clip(frames, folder / "cleanup-clip.mp4", crf=20)
    save_image(fault_page()[1], folder / "page-photo.jpg", quality=88)
    save_image(fault_keystone()[1], folder / "facade.jpg", quality=88)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--graft")
    p.add_argument("--out")
    p.add_argument("--only", default="")
    p.add_argument("--make-examples")
    a = p.parse_args()
    if a.make_examples:
        make_examples(Path(a.make_examples))
        return
    if not (a.graft and a.out):
        p.error("--graft and --out are needed")
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    c = Ctx(str(Path(a.graft).resolve()), out)
    for name in (a.only.split(",") if a.only else CHECKS):
        CHECKS[name](c)
    (out / "results.json").write_text(json.dumps(c.rows, indent=2))
    (out / "results.md").write_text(table(c.rows) + "\n")
    print(table(c.rows))
    if any(r["verdict"] != "fixed" for r in c.rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
