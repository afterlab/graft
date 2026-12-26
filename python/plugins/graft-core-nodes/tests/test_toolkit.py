"""The stable part of the core pack: every module stands alone, every name is documented and typed, and the functions that replaced
several copies give what each copy gave."""

from __future__ import annotations

import importlib.util
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import graft as g
import torch

from graft_core import packs
from graft_core.toolkit import audio, lora, video

REPO = Path(__file__).resolve().parents[4]
MODULES = ("attention", "audio", "cameras", "descriptors", "family", "images", "lora", "onnx", "references", "sampling", "saving", "svg", "text", "video", "weights")


def public_api():
    spec = importlib.util.spec_from_file_location("public_api", REPO / "tools/public_api.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Modules(unittest.TestCase):
    def test_importing_one_does_not_import_the_others(self):
        code = ("import importlib, sys\n"
                f"for name in {MODULES!r}:\n"
                "    for loaded in [m for m in sys.modules if m.startswith('graft_core.toolkit')]:\n"
                "        del sys.modules[loaded]\n"
                "    module = importlib.import_module('graft_core.toolkit.' + name)\n"
                "    got = {m.removeprefix('graft_core.toolkit.') for m in sys.modules if m.startswith('graft_core.toolkit.')}\n"
                "    assert got == {name}, (name, got)\n"
                "    assert module.__doc__ and all(hasattr(module, n) for n in module.__all__), name\n"
                "    loose = getattr(module, 'PROVISIONAL', ())\n"
                "    assert not {*loose} & {*module.__all__} and all(hasattr(module, n.partition('.')[0]) for n in loose), name\n")
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=os.environ)
        self.assertEqual(done.returncode, 0, done.stderr[-2000:])

    def test_the_package_lists_its_modules(self):
        import graft_core.toolkit as package

        self.assertEqual(sorted(p.stem for p in Path(package.__file__).parent.glob("*.py") if p.stem != "__init__"), sorted(MODULES))
        for name in MODULES:
            self.assertIn(f"- `{name}`: ", package.__doc__)

    def test_every_public_name_is_documented_and_typed(self):
        api = public_api()
        self.assertEqual(api.modules(), ["graft", *(f"graft_core.toolkit.{m}" for m in MODULES)])
        missing = []
        for name in api.modules():
            module = importlib.import_module(name)
            for key in [*api.public(module), *(n for n in api.provisional(module) if "." not in n)]:
                missing += [f"{name}.{line}" for line in api.unfinished(key, getattr(module, key))]
        self.assertEqual(missing, [])

    def test_no_promised_name_rests_on_a_provisional_one(self):
        self.assertEqual(public_api().between(), [])

    def test_the_printed_signatures_do_not_depend_on_the_run(self):
        api = public_api()
        lines = [line for m in ("graft", "graft_core.toolkit.weights") for k in api.public(importlib.import_module(m))
                 for line in api.describe(k, getattr(importlib.import_module(m), k))]
        self.assertIn("def file_sha256(path: str | Path) -> str", lines)
        self.assertEqual([line for line in lines if " at 0x" in line or str(REPO) in line], [])


class Audio(unittest.TestCase):
    def test_the_two_resamplers_keep_their_names_apart(self):
        x = torch.sin(torch.arange(4800) * 0.05)[None]
        self.assertEqual((audio.resample(x, 48000, 16000).shape, audio.resample_sinc(x, 48000, 16000).shape), ((1, 1600), (1, 1600)))
        self.assertFalse(torch.equal(audio.resample(x, 48000, 16000), audio.resample_sinc(x, 48000, 16000)))

    def test_audio_is_fitted_to_the_clip(self):
        from graft_core.video import nodes

        self.assertIs(nodes.fit_audio, audio.fit_audio)
        sound = g.AudioValue(waveform=torch.ones(1, 2, 1000), sample_rate=1000)
        longer = audio.fit_audio(sound, 48, 24.0).waveform
        self.assertEqual((longer.shape, float(longer.sum())), ((1, 2, 2000), 2000.0))
        self.assertEqual(audio.fit_audio(sound, 12, 24.0).waveform.shape, (1, 2, 500))
        self.assertIsNone(audio.fit_audio(None, 12, 24.0))


class Lora(unittest.TestCase):
    def test_an_index_is_kept_until_the_file_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            base = Path(folder) / "model.safetensors"
            base.write_bytes(b"one")
            built = []

            def build() -> lora.ComponentIndex:
                built.append(base.stat().st_size)
                return lora.direct_index("transformer", {"a.weight": (2, 2)})

            first = lora.cached_index("test.arch", base, build)
            self.assertIs(lora.cached_index("test.arch", base, build), first)
            self.assertIsNot(lora.cached_index("other.arch", base, build), first)
            base.write_bytes(b"another")
            self.assertIsNot(lora.cached_index("test.arch", base, build), first)
            self.assertEqual(built, [3, 3, 7])


class Video(unittest.TestCase):
    def test_the_room_a_vae_asks_for_gives_it_the_budget_it_needs(self):
        """`device_budget` takes a share of the free memory and a reserve off; `room_for` asks for that much more."""
        from graft_core.video import tiling

        for need in (1, 3 << 30, 12345678901):
            free = packs.room_for(need)
            with mock.patch.multiple(torch.cuda, is_available=lambda: True, mem_get_info=lambda d: (free, free), memory_reserved=lambda d: 0,
                                     memory_allocated=lambda d: 0):
                self.assertIn(tiling.device_budget("cuda") - need, (0, 1))

    def test_every_pack_runs_the_same_ffmpeg(self):
        from graft_core.video import ffmpeg
        from graft_media import ffmpeg as media

        with tempfile.TemporaryDirectory() as folder:
            exe = Path(folder) / ("ffmpeg.exe" if sys.platform == "win32" else "ffmpeg")
            exe.write_bytes(b"")
            exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
            for value in (str(exe), folder, f'"{exe}"'):
                for find in (ffmpeg.find_ffmpeg, media.find):
                    find.cache_clear()
                with self.subTest(value), mock.patch.dict(os.environ, {"GRAFT_FFMPEG": value}), mock.patch.object(ffmpeg, "version", lambda exe: "test"):
                    self.assertEqual((video.find_ffmpeg(), media.find("ffmpeg")), (str(exe), str(exe)))
            for find in (ffmpeg.find_ffmpeg, media.find):
                find.cache_clear()
            with mock.patch.dict(os.environ, {"GRAFT_FFMPEG": str(exe) + "-gone"}), self.assertRaisesRegex(g.UserError, "which is not a file; set the \\[media\\] ffmpeg key"):
                video.find_ffmpeg()


class Moved(unittest.TestCase):
    def test_audio_latent_rates_come_from_the_families(self):
        import graft_ltx.family  # noqa: F401 - registers ltx2
        import graft_music.stable_audio3.family  # noqa: F401 - registers stable_audio
        from graft_media import audio_latent as lat

        self.assertEqual({a: lat.rate_of(a) for a in lat.FAMILIES}, {"ltx2": 25.0, "stable_audio": 44100 / 4096})
        self.assertEqual({a: lat.empty_shape(a, 7, 2) for a in lat.FAMILIES}, {"ltx2": (2, 128, 7), "stable_audio": (2, 256, 7)})
        self.assertEqual((lat.rate_of("custom", 12.5), lat.empty_shape("custom", 7, 1, 8, 16)), (12.5, (1, 8, 7, 16)))
        self.assertEqual([lat.seconds_to_frames("stable_audio", 10.0, r) for r in ("round", "ceil", "floor")], [108, 108, 107])
        with self.assertRaisesRegex(ValueError, "unknown audio latent family 'sdxl'"):
            lat.rate_of("sdxl")

    def test_the_prompt_of_flux2_dev_is_unchanged(self):
        from graft_flux2.text import DEV_RECIPE, dev_recipe

        want = ("<s>[SYSTEM_PROMPT]You are an AI that reasons about image descriptions. You give structured responses focusing on object "
                "relationships, object\nattribution and actions without speculation.[/SYSTEM_PROMPT][INST]a fox {1}[/INST]")
        self.assertEqual(DEV_RECIPE.render("a fox {1}", None, None).text, want)
        self.assertEqual((DEV_RECIPE.id, DEV_RECIPE.max_length, DEV_RECIPE.taps.layers, DEV_RECIPE.taps.combine, DEV_RECIPE.post, DEV_RECIPE.padding),
                         ("flux2.dev", 512, (10, 20, 30), "concat", "keep_pads", "right"))
        self.assertEqual((dev_recipe(64).id, dev_recipe(64).max_length), ("flux2.dev.64", 64))


if __name__ == "__main__":
    unittest.main()
