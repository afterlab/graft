"""The cards of the model library: what a card may say, the licence sentences, and that the cards of this repository's packs point at
models, templates and parts that exist (the parts of a template are read by Graft itself: crates/graft-core cards tests)."""

import json
import unittest
from collections import Counter
from pathlib import Path

from graft import licences
from graft.card_decl import SECTIONS, SUMMARY_LENGTH, DeclError, cards
from graft.model_decl import models

REPO = Path(__file__).parents[3]
MANIFESTS = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((REPO / "python" / "plugins").glob("*/graft-plugin.json"))]


def model(mid, **extra):
    return {"id": mid, "kind": "vae", "huggingface": {"repo": "owner/name", "revision": "c0"},
            "files": [{"path": f"{mid}.safetensors", "size": 3, "sha256": "a" * 64}], **extra}


def card(**changes):
    whole = {"id": "tiny", "title": "Tiny", "maker": "Example Lab", "section": "pictures", "summary": "Small pictures",
             "versions": [{"label": "int8", "models": ["net"]}], **changes}
    return {k: v for k, v in whole.items() if v is not None}


def declare(*entries):
    return cards({"cards": list(entries)}, [{"id": "net"}, {"id": "net-small"}, {"id": "lora"}], "pyproject.toml")


class Card(unittest.TestCase):
    def test_a_plugin_without_cards_has_none(self):
        self.assertEqual(cards({}, [], "pyproject.toml"), [])

    def test_a_card_reaches_the_manifest(self):
        [one] = declare(card(pick=True, tags=["small"], extras=["lora", "graft.core/clip-l"], template="tiny",
                             versions=[{"label": "int8", "models": ["net"]}, {"label": "old", "models": ["net-small"], "by_hand": True}]))
        self.assertEqual(one["versions"], [{"label": "int8", "models": ["net"]}, {"label": "old", "models": ["net-small"], "by_hand": True}])
        self.assertEqual((one["pick"], one["extras"], one["template"]), (True, ["lora", "graft.core/clip-l"], "tiny"))
        self.assertFalse({"pick", "extras", "template", "tags"} & set(declare(card())[0]))

    def test_what_is_wrong_is_said(self):
        for why, wrong in {
            "unknown keys sumary": card(sumary="x"),
            "summary has 73 characters": card(summary="x" * 73),
            "summary is one line": card(summary="two\nlines"),
            "maker is one line": card(maker=None),
            "section is one of": card(section="images"),
            "versions lists what can be downloaded": card(versions=[]),
            "no declared model of this plugin": card(versions=[{"label": "a", "models": ["gone"]}]),
            "names 'nowhere'": card(extras=["nowhere"]),
            "same label": card(versions=[{"label": "a", "models": ["net"]}, {"label": "a", "models": ["net-small"]}]),
            "one version has to be recommended": card(versions=[{"label": "a", "models": ["net"], "by_hand": True}]),
            "template is the name of a workflow": card(template=""),
        }.items():
            with self.subTest(why), self.assertRaisesRegex(DeclError, why):
                declare(wrong)

    def test_a_model_is_a_version_of_one_card(self):
        with self.assertRaisesRegex(DeclError, "net is a version of the card tiny already"):
            declare(card(), card(id="other"))


class Licence(unittest.TestCase):
    def one(self, **lic):
        [entry] = models({"models": [model("net", license=lic)]}, "pyproject.toml")
        return entry["license"]

    def test_a_known_licence_gets_its_sentence(self):
        self.assertEqual(self.one(name="Apache-2.0"), {"name": "Apache-2.0", "plain": "Free to use, also commercially", "terms": "free"})
        nc = self.one(name="cc-by-nc-4.0")
        self.assertEqual((nc["plain"], nc["terms"], nc["note"]), ("Non-commercial use only", "non_commercial", "Non-commercial use only"))

    def test_another_licence_brings_its_own_words_and_a_known_one_keeps_the_tables(self):
        own = self.one(name="house", plain="Ask us first", terms="limits")
        self.assertEqual((own["plain"], own["terms"]), ("Ask us first", "limits"))
        self.assertEqual(self.one(name="house"), {"name": "house"})
        self.assertEqual(self.one(name="mit", plain="Mine", terms="limits")["plain"], "Free to use, also commercially")
        for wrong in ({"name": "house", "plain": "x"}, {"name": "house", "terms": "free"},
                      {"name": "house", "plain": "x", "terms": "sometimes"}):
            with self.subTest(wrong), self.assertRaises(DeclError):
                self.one(**wrong)

    def test_the_table_is_well_formed(self):
        for name, (terms, plain) in licences.LICENCES.items():
            self.assertEqual(name, name.lower())
            self.assertIn(terms, licences.TERMS)
            self.assertEqual(plain, plain.strip().rstrip("."))


class ShippedCards(unittest.TestCase):
    declared = {f"{m['name']}/{d['id']}": d for m in MANIFESTS for d in m.get("models", [])}
    cards = [(m["name"], c) for m in MANIFESTS for c in m.get("cards", [])]

    def whole(self, pack, name):
        return name if "/" in name else f"{pack}/{name}"

    def test_there_is_a_card_for_every_section(self):
        self.assertGreaterEqual(len(self.cards), 84)
        self.assertEqual({c["section"] for _, c in self.cards}, set(SECTIONS))

    def test_no_id_or_title_is_used_twice(self):
        for key in ("id", "title"):
            twice = [k for k, n in Counter(c[key] for _, c in self.cards).items() if n > 1]
            self.assertEqual(twice, [], key)

    def test_every_model_a_card_names_is_declared_and_in_one_card(self):
        of = Counter()
        for pack, c in self.cards:
            versions = {self.whole(pack, m) for v in c["versions"] for m in v["models"]}
            of.update(versions)
            for name in versions | {self.whole(pack, m) for m in c.get("extras", [])}:
                self.assertIn(name, self.declared, c["id"])
        self.assertEqual([m for m, n in of.items() if n > 1], [])

    def test_every_template_exists(self):
        shipped = {p.stem for p in (REPO / "assets" / "templates").glob("*.graft")}
        for _, c in self.cards:
            with self.subTest(c["id"]):
                self.assertIn(c.get("template"), shipped)

    def test_a_summary_is_one_short_line_without_a_full_stop(self):
        for _, c in self.cards:
            with self.subTest(c["id"]):
                self.assertLessEqual(len(c["summary"]), SUMMARY_LENGTH)
                self.assertNotRegex(c["summary"], r"\n|\.$|!")

    def test_every_licence_has_one_plain_sentence(self):
        said = {}
        for name, d in self.declared.items():
            lic = d.get("license", {})
            self.assertTrue(lic.get("plain") and lic.get("terms"), f"{name}: no plain words for the licence {lic.get('name')!r}")
            self.assertEqual(said.setdefault(lic["name"].lower(), lic["plain"]), lic["plain"], name)

    def test_no_3d_card_is_a_pick(self):
        self.assertEqual([c["id"] for _, c in self.cards if c.get("pick") and c["section"] == "3d"], [])


if __name__ == "__main__":
    unittest.main()
