"""Models a plugin declares for download: what Graft would refuse is an error in the build.

Run in a worker environment: `python -m unittest discover -s python/graft-worker/tests`."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from graft import model_decl

REPO = Path(__file__).parents[3]


def declared(**keys) -> dict:
    path = keys.pop("path", "split_files/text_encoders/te.safetensors")
    return {"id": "encoder", "title": "Encoder", "kind": "text_encoder", "huggingface": {"repo": "owner/name", "revision": "c0"},
            "files": [{"path": path, "size": 3, "sha256": "a" * 64}], **keys}


def build(*decls: dict) -> list[dict]:
    return model_decl.models({"models": list(decls)}, "pyproject.toml")


class Declarations(unittest.TestCase):
    def test_a_single_file_may_sit_in_a_folder_of_its_repo(self):
        [model] = build(declared())
        self.assertEqual(model["files"][0]["path"], "split_files/text_encoders/te.safetensors")

    def test_a_path_that_leaves_its_folder_is_an_error(self):
        for path in ["../te.safetensors", "a/../../te.safetensors", "/etc/te.safetensors", "C:/te.safetensors", "a\\te.safetensors",
                     "a//te.safetensors", "a/./te.safetensors", ".hidden/te.safetensors", "a/", ""]:
            for folder in (False, True):
                with self.subTest(path=path, folder=folder), self.assertRaisesRegex(model_decl.DeclError, "must be relative"):
                    build(declared(path=path, folder=folder))

    def test_what_graft_refuses_is_an_error(self):
        file = declared()["files"][0]
        for why, decl in {
            "listed twice": declared(folder=True, files=[file, {**file, "path": file["path"].upper()}]),
            "exactly one file": declared(files=[file, {**file, "path": "b"}]),
            "sha256": declared(files=[{**file, "sha256": "A" * 64}]),
            "https": declared(huggingface=None, files=[{**file, "url": "http://example.org/te"}]),
            "owner/name": declared(huggingface={"repo": "owner/na me", "revision": "c0"}),
            "not a commit": declared(huggingface={"repo": "owner/name", "revision": "a/b"}),
            "none of the patterns": declared(huggingface={"repo": "owner/name", "revision": "c0", "patterns": ["*.bin"]}),
            "kind must be": declared(kind="Text encoder"),
            "arch must be": declared(arch="Qwen 3"),
            "id must be": declared(id="Encoder"),
        }.items():
            with self.subTest(why), self.assertRaisesRegex(model_decl.DeclError, why):
                build(decl)
        with self.assertRaisesRegex(model_decl.DeclError, "installed over encoder"):
            build(declared(), declared(id="other", path="elsewhere/TE.safetensors"))

    def test_the_kind_of_a_plugin_starts_with_its_name(self):
        self.assertEqual(build(declared(kind="acme_thing.encoder"))[0]["kind"], "acme_thing.encoder")
        for kind in ("acme.", ".encoder", "acme..encoder"):
            with self.subTest(kind), self.assertRaisesRegex(model_decl.DeclError, "kind must be"):
                build(declared(kind=kind))

    def test_every_committed_declaration_still_builds(self):
        count = 0
        for manifest in sorted(REPO.glob("python/plugins/*/graft-plugin.json")):
            models = []
            for m in json.loads(manifest.read_text(encoding="utf-8")).get("models", []):
                source = m.pop("source")
                if source.pop("type") == "hugging_face":
                    m["huggingface"] = source
                models.append(m)
            count += len(build(*models))
        self.assertGreaterEqual(count, 38)


if __name__ == "__main__":
    unittest.main()
