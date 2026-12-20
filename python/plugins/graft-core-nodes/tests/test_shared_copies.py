"""Copies that became one: picture fitting (`cover_crop`), frame rounding (`video.frames`), the `auto` dtype (`auto_dtype`) and the
safetensors type names (`FILE_DTYPES`, `FILE_LABELS`). Each `old_*` is the code the copies had in 0.1.0, word for word; the shared
function gives the same bits for every size, aspect ratio, dtype and frame count tried. The last test of each class fails when one more
copy appears."""

from __future__ import annotations

import random
import re
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from graft_core.family import descriptor as D
from graft_core.image.scale import cover_crop
from graft_core.video import frames as vf

PLUGINS = Path(__file__).resolve().parents[2]


def old_wan_fit(tensor, width, height):  # Wan image to video, first picture
    x = tensor[:1, ..., :3].float().permute(0, 3, 1, 2)
    h, w = x.shape[-2:]
    scale = max(width / w, height / h)
    nh, nw = max(height, round(h * scale)), max(width, round(w * scale))
    if (nh, nw) != (h, w):
        x = F.interpolate(x, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True)
    top, left = (nh - height) // 2, (nw - width) // 2
    return x[0, :, top:top + height, left:left + width].clamp(0, 1).permute(1, 2, 0).contiguous()


def old_fun_fit(tensor, width, height):  # Wan Fun, every picture, 16 at a time
    x = tensor[..., :3].float().permute(0, 3, 1, 2)
    h, w = x.shape[-2:]
    scale = max(width / w, height / h)
    nh, nw = max(height, round(h * scale)), max(width, round(w * scale))
    if (nh, nw) != (h, w):
        x = torch.cat([F.interpolate(c, size=(nh, nw), mode="bicubic", align_corners=False, antialias=True) for c in x.split(16)])
    top, left = (nh - height) // 2, (nw - width) // 2
    return x[:, :, top:top + height, left:left + width].clamp(0, 1).permute(0, 2, 3, 1).contiguous()


def old_v2v_crop(frames, width, height):  # video to video, fit crop: always resized
    h, w = int(frames.shape[1]), int(frames.shape[2])
    x = frames.permute(0, 3, 1, 2)
    s = max(width / w, height / h)
    nh, nw = max(height, round(h * s)), max(width, round(w * s))
    x = F.interpolate(x, size=(nh, nw), mode="bicubic", antialias=True, align_corners=False)
    top, left = (nh - height) // 2, (nw - width) // 2
    x = x[..., top:top + height, left:left + width]
    return x.clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()


def old_ltx_fit(pixels, width, height):
    x = pixels[..., :3].permute(0, 3, 1, 2).float()
    h, w = x.shape[-2:]
    s = max(height / h, width / w)
    nh, nw = max(height, round(h * s)), max(width, round(w * s))
    x = torch.nn.functional.interpolate(x, size=(nh, nw), mode="bilinear", antialias=True, align_corners=False)
    top, left = (nh - height) // 2, (nw - width) // 2
    return x[:, :, top : top + height, left : left + width].clamp(0, 1)


def old_media_cover(x, h, w):  # Trim and fit, cover; x is [B, C, H, W]
    H, W = x.shape[2], x.shape[3]
    s = max(h / H, w / W)
    nh, nw = max(1, round(H * s)), max(1, round(W * s))
    y = F.interpolate(x, size=(nh, nw), mode="bilinear", antialias=True, align_corners=False)
    t, l = (nh - h) // 2, (nw - w) // 2
    return y[:, :, t:t + h, l:l + w]


def old_animate_near(frames, width, height):  # Wan Animate letterbox, a shape that nearly fits
    h, w = frames.shape[1:3]
    nh, nw = max(height, round(width / w * h)), max(width, round(height / h * w))
    top, left = (nh - height) // 2, (nw - width) // 2
    x = F.interpolate(frames.permute(0, 3, 1, 2).float(), size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    return x[:, :, top:top + height, left:left + width].permute(0, 2, 3, 1).clamp(0, 1)


def sizes(seed: int, count: int):
    """(source height, source width, target height, target width): any, nearly the target's shape, its aspect, one side the same, the same."""
    rnd = random.Random(seed)
    for _ in range(count):
        H, W = rnd.choice([16, 24, 32, 48, 64, 96]), rnd.choice([16, 24, 32, 48, 64, 96, 128])
        kind = rnd.choice(["any", "any", "near", "aspect", "height", "width", "same"])
        if kind == "any":
            h, w = rnd.randint(8, 150), rnd.randint(8, 150)
        elif kind == "near":
            h = rnd.randint(30, 120)
            w = max(8, round(h * W / H * rnd.uniform(0.95, 1.05)))
        elif kind == "aspect":
            s = rnd.choice([0.5, 0.75, 1.5, 2, 3])
            h, w = max(8, round(H * s)), max(8, round(W * s))
        elif kind == "height":
            h, w = H, rnd.choice([10, 17, 33, 100])
        elif kind == "width":
            h, w = rnd.choice([10, 17, 33, 100]), W
        else:
            h, w = H, W
        yield h, w, H, W


def pictures(n, h, w, channels=3, dtype=torch.float32, wild=False, seed=0):
    gen = torch.Generator().manual_seed(seed)
    x = torch.rand(n, h, w, channels, generator=gen)
    if wild:  # outside 0..1, a negative zero
        x = x * 3 - 1
        x.view(-1)[0] = -0.0
    return x.to(dtype)


class PictureFitting(unittest.TestCase):
    def same(self, got, want, *what):
        self.assertEqual(got.dtype, want.dtype, what)
        self.assertEqual(got.stride(), want.stride(), what)
        self.assertTrue(torch.equal(got, want), what)

    def test_the_first_picture_of_wan_image_to_video(self):
        for i, (h, w, H, W) in enumerate(sizes(1, 120)):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                x = pictures(2, h, w, 4 if i % 5 == 0 else 3, dtype, i % 4 == 0, i)
                got = cover_crop(x[:1, ..., :3].float().permute(0, 3, 1, 2), W, H)[0].clamp(0, 1).permute(1, 2, 0).contiguous()
                self.same(got, old_wan_fit(x, W, H), h, w, H, W, dtype)

    def test_every_picture_of_wan_fun_more_than_sixteen_at_a_time(self):
        for i, (h, w, H, W) in enumerate(sizes(2, 60)):
            for n in (1, 5, 17, 20):
                x = pictures(n, h, w, 3, torch.float32, i % 4 == 0, i)
                got = cover_crop(x.permute(0, 3, 1, 2), W, H).clamp(0, 1).permute(0, 2, 3, 1).contiguous()
                self.same(got, old_fun_fit(x, W, H), h, w, H, W, n)

    def test_video_to_video_resizes_even_a_size_that_is_already_covering(self):
        for i, (h, w, H, W) in enumerate(sizes(3, 150)):
            if (h, w) == (H, W):
                continue
            x = pictures(3, h, w, 3, torch.float32, i % 4 == 0, i)
            got = cover_crop(x.permute(0, 3, 1, 2), W, H, resize_same=True).clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()
            self.same(got, old_v2v_crop(x, W, H), h, w, H, W)

    def test_ltx_guides_bilinear(self):
        for i, (h, w, H, W) in enumerate(sizes(4, 150)):
            x = pictures(2, h, w, 3, torch.float32, i % 4 == 0, i)
            got = cover_crop(x.permute(0, 3, 1, 2).float(), W, H, "bilinear", resize_same=True).clamp(0, 1)
            self.same(got, old_ltx_fit(x, W, H), h, w, H, W)

    def test_trim_and_fit_cover(self):
        for i, (h, w, H, W) in enumerate(sizes(5, 150)):
            x = pictures(2, h, w, 3, torch.float32, i % 4 == 0, i).permute(0, 3, 1, 2)
            self.same(cover_crop(x, W, H, "bilinear", resize_same=True), old_media_cover(x, H, W), h, w, H, W)

    def test_wan_animate_a_shape_that_nearly_fits(self):
        tried = 0
        for i, (h, w, H, W) in enumerate(sizes(6, 600)):
            if 1 - min((h / w) / (H / W), (w / h) / (W / H)) > 0.05:
                continue
            tried += 1
            x = pictures(2, h, w, 3, torch.float32, i % 4 == 0, i)
            got = cover_crop(x.permute(0, 3, 1, 2).float(), W, H, "bilinear", resize_same=True).permute(0, 2, 3, 1).clamp(0, 1)
            self.same(got, old_animate_near(x, W, H), h, w, H, W)
        self.assertGreater(tried, 50)

    def test_an_infinite_or_nan_pixel_goes_through_the_resize_like_before(self):
        x = pictures(2, 24, 24)
        x[0, 0, 0, 0], x[1, -1, -1, 1] = float("inf"), float("nan")
        got = cover_crop(x.permute(0, 3, 1, 2), 24, 12, resize_same=True).clamp(0.0, 1.0).permute(0, 2, 3, 1).contiguous()
        want = old_v2v_crop(x, 24, 12)
        self.assertTrue(torch.equal(got.isnan(), want.isnan()) and torch.equal(got.nan_to_num(), want.nan_to_num()))

    def test_a_covering_size_is_left_alone_unless_asked(self):
        x = pictures(1, 20, 40).permute(0, 3, 1, 2)
        self.assertTrue(torch.equal(cover_crop(x, 40, 10), x[..., 5:15, :]))

    def test_the_cover_is_not_written_again(self):
        """`max(height, round(h * s))` outside scale.py: the copies that round or clamp differently stay, each says why."""
        found = set()
        for path in sorted(PLUGINS.glob("*/src/**/*.py")):
            if re.search(r"max\((height|width), round\(", path.read_text(encoding="utf-8")):
                found.add(path.relative_to(PLUGINS).as_posix())
        self.assertEqual(found, {
            "graft-core-nodes/src/graft_core/image/scale.py",  # the helper itself and `scale_to` (Lanczos by Pillow)
            "graft-core-nodes/src/graft_core/patches/control.py",  # a resize that returns an equal size unclamped, and black bars
            "graft-control/src/graft_control/hint.py",  # the same, for the control hint nodes
            "graft-core-nodes/src/graft_core/text/vision/resize.py",  # Pillow, for the vision encoders
        })


class FrameRounding(unittest.TestCase):
    def test_wan_latent_frames_and_back(self):
        from graft_core.family.latent import frames_to_latents, latents_to_frames
        from graft_core.family.registry import find_family

        for arch in ("wan21", "wan22"):
            layout = find_family(arch).layout(arch)
            for frames in range(1, 1200):
                latents = (frames - 1) // 4 + 1
                self.assertEqual(frames_to_latents(layout, frames), latents)
                self.assertEqual(latents_to_frames(layout, latents), (latents - 1) * 4 + 1)

    def test_ltx_eight_n_plus_one(self):
        rule = vf.parse_rule("8n+1")
        for n in range(1, 2000):
            valid = vf.valid_frames(rule, n)
            self.assertEqual(valid, 1 if n < 9 else (n - 1) // 8 * 8 + 1)
            self.assertEqual(vf.latent_frames(rule, valid), (valid - 1) // 8 + 1)
        for latents in range(1, 300):
            self.assertEqual(vf.pixel_frames(rule, latents), (latents - 1) * 8 + 1)

    def test_a_grid_of_any_step_as_the_duration_head_snaps_to(self):
        for step in (1, 4, 8, 16):
            rule = vf.parse_rule(f"{step}n+1")
            for want in range(1, 600):
                self.assertEqual(vf.valid_frames(rule, want), (want - 1) // step * step + 1)

    def test_h3_seventeen_n_plus_five_up_and_its_latents(self):
        from graft_core.families.h3 import config as C

        def old_align(frames):
            frames = max(int(frames), C.MIN_FRAMES)
            while frames % C.FRAMES_PER_CHUNK != C.LATENTS_PER_CHUNK:
                frames += 1
            return frames

        for frames in range(-5, 700):
            n = C.align_frames(frames)
            self.assertEqual(n, old_align(frames))
            self.assertEqual(C.latent_frames(n), (n - C.LATENTS_PER_CHUNK) // C.FRAMES_PER_CHUNK * C.LATENTS_PER_CHUNK + 2)

    def test_a_rule_is_its_own_layout(self):
        rule = vf.parse_rule("17n+5->5n+2")
        self.assertIs(vf.rule_of(rule), rule)
        self.assertEqual((rule.a, rule.b, rule.c, rule.d), (17, 5, 5, 2))

    def test_the_arithmetic_is_not_written_again(self):
        """`(latents - 1) * 4 + 1` and its kin: a family's rule is read in `graft_core.video.frames` only."""
        pattern = re.compile(r"\(latents - 1\) \* [48] \+ 1|\(frames - 1\) // [48] \+ 1|\(f - 1\) \* 8 \+ 1|\(lat_frames - 2\) // ")
        found = {p.relative_to(PLUGINS).as_posix() for p in sorted(PLUGINS.glob("*/src/**/*.py")) if pattern.search(p.read_text(encoding="utf-8"))}
        # h3/nodes.py takes the frames of a latent as it is given: a one-frame latent gives -12 there, 5 by the rule.
        self.assertEqual(found, {"graft-core-nodes/src/graft_core/families/h3/nodes.py"})


class DtypeChoice(unittest.TestCase):
    def test_auto_is_bf16_on_a_card_and_fp32_without(self):
        self.assertEqual(D.auto_dtype("auto", cuda=True), "bf16")
        self.assertEqual(D.auto_dtype("auto", cuda=False), "fp32")
        self.assertEqual(D.auto_dtype("auto", gpu="fp16", cuda=True), "fp16")
        self.assertEqual(D.auto_dtype("auto", gpu="fp16", cuda=False), "fp32")

    def test_a_listed_choice_is_itself_and_another_is_refused_with_the_list(self):
        for choice in ("bf16", "fp16", "fp32"):
            self.assertEqual(D.auto_dtype(choice, ("bf16", "fp16", "fp32")), choice)
        with self.assertRaises(Exception) as err:
            D.auto_dtype("fp8", {"bf16": 1, "fp32": 2})
        self.assertEqual(str(err.exception), "dtype must be auto or one of ['bf16', 'fp32'], got 'fp8'")

    def test_compute_dtype(self):
        self.assertEqual(D.compute_dtype("auto", cuda=True), torch.bfloat16)
        self.assertEqual(D.compute_dtype("auto", cuda=False), torch.float32)
        self.assertEqual([D.compute_dtype(c) for c in ("bf16", "fp16", "fp32")], [torch.bfloat16, torch.float16, torch.float32])

    def test_a_card_that_this_process_sees_is_the_default(self):
        self.assertEqual(D.auto_dtype("auto"), "bf16" if torch.cuda.is_available() else "fp32")

    def test_the_choice_is_not_written_again(self):
        found = set()
        for path in sorted(PLUGINS.glob("*/src/**/*.py")):
            lines = path.read_text(encoding="utf-8").splitlines()
            for i, line in enumerate(lines):
                if "cuda.is_available()" in line and any('"auto"' in other for other in lines[max(0, i - 3) : i + 3]):
                    found.add(path.relative_to(PLUGINS).as_posix())
        # trellis2 reads the dtype the file stores, which is not a label of the choice; the probes pick a device, flux a kernel
        self.assertEqual({p for p in found if "probe" not in p and not p.endswith("flux/nodes.py")},
                         {"graft-core-nodes/src/graft_core/family/descriptor.py", "graft-3d/src/graft_3d/trellis2/loaders.py"})


class FileTypeNames(unittest.TestCase):
    def test_the_tables(self):
        self.assertEqual(D.FILE_DTYPES, {"F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2", "BF16": "bfloat16", "F16": "float16", "F32": "float32"})
        self.assertEqual(D.FILE_LABELS, {"F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2", "BF16": "bf16", "F16": "fp16", "F32": "fp32"})

    def test_every_family_has_the_same_table_as_in_0_1_0(self):
        import importlib

        want = {
            ("graft_core.flux.transformer", "FILE_DTYPES"): D.FILE_DTYPES,
            ("graft_core.families.zimage.checkpoint", "_FORMATS"): {**D.FILE_DTYPES, "I8": "int8", "U8": "uint8"},
            ("graft_core.families.anima.inspect", "_FORMATS"): D.FILE_LABELS,
            ("graft_core.families.moss.inspect", "_FORMATS"): {**D.FILE_LABELS, "I8": "int8", "U8": "uint8"},
            ("graft_core.families.krea2.inspect", "_DTYPES"): {**D.FILE_LABELS, "I8": "int8"},
            ("graft_core.families.wan.inspect", "_DTYPES"): {**D.FILE_LABELS, "I8": "int8"},
        }
        for (module, name), table in want.items():
            self.assertEqual(getattr(importlib.import_module(module), name), table, module)

    def test_the_tables_are_not_written_again(self):
        found = {p.relative_to(PLUGINS).as_posix() for p in sorted(PLUGINS.glob("*/src/**/*.py")) if '"F8_E4M3": "' in p.read_text(encoding="utf-8")}
        self.assertEqual(found, {
            "graft-core-nodes/src/graft_core/family/descriptor.py",  # the home
            "graft-core-nodes/src/graft_core/components/quant/detect.py",  # the labels and F64, in the quantisation code
            "graft-core-nodes/src/graft_core/text/registry.py",  # the labels and I8, U8 of the text encoders
            "graft-core-nodes/src/graft_core/text/encoders/__init__.py",  # the same
        })


if __name__ == "__main__":
    unittest.main()
