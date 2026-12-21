"""What a plugin says of the files Graft may download for it."""

import unittest

from graft.model_decl import DeclError, models


def entry(mid, **extra):
    file = {"path": f"{mid}.safetensors", "size": 3, "sha256": "a" * 64}
    return {"id": mid, "kind": "vae", "huggingface": {"repo": "owner/name", "revision": "c0"}, "files": [file], **extra}


def declare(*entries):
    return models({"models": list(entries)}, "pyproject.toml")


class AlsoAndNeeds(unittest.TestCase):
    def test_they_reach_the_manifest(self):
        first, second = declare(entry("net", also=["checkpoint"], needs=["vocoder"]), entry("vocoder"))
        self.assertEqual((first["also"], first["needs"]), (["checkpoint"], ["vocoder"]))
        self.assertFalse({"also", "needs"} & set(second))

    def test_a_companion_is_another_model_of_the_same_plugin(self):
        for needs in (["nowhere"], ["net"]):
            with self.assertRaisesRegex(DeclError, "which is no other model of this plugin"):
                declare(entry("net", needs=needs))

    def test_anything_but_a_list_of_names_is_refused(self):
        for wrong in ({"also": "vae"}, {"needs": [1]}, {"also": ["Not A Kind"]}):
            with self.assertRaises(DeclError):
                declare(entry("net", **wrong))


if __name__ == "__main__":
    unittest.main()
