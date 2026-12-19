"""The text-selection nodes of the utilities pack: what they pick, that a seed repeats, and the empty and missing inputs.

Run in a worker environment: `python -m unittest discover -s python/plugins/graft-utils/tests`."""

from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g

from graft_utils import text_nodes as t

CTX = SimpleNamespace(log=logging.getLogger("test"))
NODES = {"DynamicString", "RandomLineFromFile", "RoundRobin", "TagSelector"}


class Declaration(unittest.TestCase):
    def test_the_four_nodes_are_declared_for_the_cpu_with_a_seed_or_position(self):
        specs = {d.spec["id"]: d.spec for d in g.declarations() if d.spec["id"] in NODES}
        self.assertEqual(set(specs), NODES)
        for spec in specs.values():
            self.assertEqual(spec["resources"].get("device"), "cpu")
        self.assertEqual([i["ty"] for i in specs["DynamicString"]["inputs"]], ["String", "Seed"])
        self.assertEqual([o["name"] for o in specs["RoundRobin"]["outputs"]], ["selected_item", "progress_info", "batch_count_needed"])


class Picking(unittest.TestCase):
    def test_a_seed_picks_the_same_line_every_time_and_blank_lines_never_count(self):
        text = "ducks\n\n  dogs  \n   \ncats"
        seen = {t.dynamic_string(CTX, text_list=text, seed=s)["text"] for s in range(40)}
        self.assertEqual(seen, {"ducks", "dogs", "cats"})
        self.assertEqual(t.dynamic_string(CTX, text_list=text, seed=7), t.dynamic_string(CTX, text_list=text, seed=7))

    def test_an_empty_list_gives_an_empty_string(self):
        self.assertEqual(t.dynamic_string(CTX, text_list=" \n\n", seed=1), {"text": ""})

    def test_a_line_is_picked_from_a_file_in_either_encoding_and_a_missing_or_huge_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "a.txt").write_bytes(b"\xef\xbb\xbfone\ntwo\n")  # with a byte order mark
            (root / "latin.txt").write_bytes(b"caf\xe9\n")
            (root / "empty.txt").write_text("\n \n")
            self.assertIn(t.random_line_from_file(CTX, file=SimpleNamespace(path=str(root / "a.txt")), seed=3)["text"], {"one", "two"})
            self.assertEqual(t.random_line_from_file(CTX, file=SimpleNamespace(path=str(root / "latin.txt")), seed=3)["text"], b"caf\xe9".decode("latin-1"))
            self.assertEqual(t.random_line_from_file(CTX, file=SimpleNamespace(path=str(root / "empty.txt")), seed=3)["text"], "")
            with self.assertRaisesRegex(g.UserError, "does not exist"):
                t.random_line_from_file(CTX, file=SimpleNamespace(path=str(root / "none.txt")), seed=3)
            big = root / "big.txt"
            big.write_bytes(b"x" * (t.MAX_BYTES + 1))
            with self.assertRaisesRegex(g.UserError, "larger than"):
                t.random_line_from_file(CTX, file=SimpleNamespace(path=str(big)), seed=3)


class RoundRobin(unittest.TestCase):
    def run_at(self, position: int, per: int = 2) -> dict:
        return t.round_robin(CTX, text_list="A\nB\nC", images_per_item=per, position=position)

    def test_every_item_gets_its_runs_before_the_next_and_the_pass_wraps(self):
        picked = [self.run_at(n)["selected_item"] for n in range(8)]
        self.assertEqual(picked, ["A", "A", "B", "B", "C", "C", "A", "A"])
        out = self.run_at(3)
        self.assertEqual((out["batch_count_needed"], out["progress_info"]), (6, "B: 2/2 | Total: 4/6"))

    def test_no_items_is_a_message_and_not_a_division_by_zero(self):
        self.assertEqual(t.round_robin(CTX, text_list="", images_per_item=3, position=5),
                         {"selected_item": "", "progress_info": "No items", "batch_count_needed": 0})


class Tags(unittest.TestCase):
    def test_sections_are_joined_and_keys_ignore_case_and_spaces(self):
        presets = "[Superman]\nmovie, hero\nblue\n\n[Batman]\ndark"
        self.assertEqual(t.parse_presets(presets), {"superman": "movie, hero, blue", "batman": "dark"})
        self.assertEqual(t.tag_selector(CTX, trigger_word="  SUPERMAN ", presets=presets, default_value="x"), {"text": "movie, hero, blue"})

    def test_the_older_key_value_lines_still_work(self):
        self.assertEqual(t.parse_presets("Cat: small, furry\nDog : big"), {"cat": "small, furry", "dog": "big"})

    def test_an_unknown_or_empty_key_gives_the_default(self):
        presets = "[A]\nx"
        self.assertEqual(t.tag_selector(CTX, trigger_word="B", presets=presets, default_value="fallback"), {"text": "fallback"})
        self.assertEqual(t.tag_selector(CTX, trigger_word="", presets=presets, default_value=None), {"text": ""})


if __name__ == "__main__":
    unittest.main()
