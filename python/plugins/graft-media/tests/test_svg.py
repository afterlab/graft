"""The SVG nodes: finding the drawing in a model's text, checking it, and loading, previewing and saving the file."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import graft as g

from graft_core.toolkit.svg import check_svg, extract_svg, svg_document
from graft_media.svg import nodes

SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20"><rect width="4" height="4"/></svg>'


class Context:
    """What the nodes use of a context."""

    def __init__(self, folder: Path) -> None:
        self.folder, self.count = folder, 0

    def temp_path(self, suffix: str) -> Path:
        self.count += 1
        return self.folder / f"t{self.count}{suffix}"

    def sink(self):
        return SimpleNamespace(output_dir=str(self.folder / "out"), filename_prefix="graft")

    def emit_file(self, path: Path, mime: str, *, meta=None):
        return SimpleNamespace(path=str(path), mime=mime, meta=meta)


class Text(unittest.TestCase):
    def test_the_first_svg_is_taken_out_of_prose_and_fences(self):
        text = f"Here it is:\n```svg\n{SVG}\n```\nand another <svg></svg>"
        self.assertEqual(extract_svg(text), SVG)

    def test_nested_svg_elements_and_comments_do_not_end_it_early(self):
        nested = '<svg a=">"><!-- </svg> --><svg><g/></svg><![CDATA[</svg>]]></svg>'
        self.assertEqual(extract_svg(f"x {nested} </svg>"), nested)

    def test_an_unfinished_svg_is_none(self):
        self.assertIsNone(extract_svg("<svg><rect/>"))
        with self.assertRaisesRegex(g.UserError, "no complete"):
            svg_document("<svg><rect/>")

    def test_missing_namespaces_are_declared(self):
        document = svg_document('<svg width="5"><use xlink:href="#a"/></svg>')
        self.assertIn('xmlns="http://www.w3.org/2000/svg"', document)
        self.assertIn('xmlns:xlink="http://www.w3.org/1999/xlink"', document)
        self.assertEqual(svg_document(SVG), SVG)

    def test_the_stated_size_is_read(self):
        self.assertEqual(check_svg(SVG.encode()), (40.0, 20.0))
        self.assertEqual(check_svg(b'<svg viewBox="0 0 8 9"/>'), (8.0, 9.0))

    def test_what_is_not_an_svg_is_refused(self):
        entities = '<!DOCTYPE svg [<!ENTITY a "aaaa">]><svg>&a;</svg>'
        for data, say in [(b"<svg><g></svg>", "not valid XML"), (b"<html/>", "not an SVG"), (entities.encode(), "entities"),
                          (b"<svg>" + b"<g/>" * 100_000 + b"</svg>", "elements")]:
            with self.subTest(say=say), self.assertRaisesRegex(g.UserError, say):
                check_svg(data)


class Nodes(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.ctx = Context(self.dir)
        self.source = self.dir / "mark.svg"
        self.source.write_text(SVG, encoding="utf-8")

    def value(self, path: Path):
        return SimpleNamespace(path=str(path))

    def test_load_and_preview_keep_the_file_and_its_size(self):
        loaded = nodes.load_svg(self.ctx, file=self.value(self.source))["file"]
        self.assertEqual((loaded.mime, loaded.meta["width"], loaded.meta["height"]), ("image/svg+xml", 40, 20))
        shown = nodes.preview_svg(self.ctx, file=loaded)["file"]
        self.assertEqual(Path(shown.path).read_text(encoding="utf-8"), SVG)
        self.assertEqual(shown.meta["role"], "preview")

    def test_save_writes_numbered_files_in_the_output_folder(self):
        for n in (1, 2):
            saved = nodes.save_svg(self.ctx, file=self.value(self.source), filename_prefix="marks/logo")["file"]
            self.assertEqual(Path(saved.path), self.dir / "out" / "marks" / f"logo_{n:05}.svg")
            self.assertEqual(Path(saved.path).read_text(encoding="utf-8"), SVG)

    def test_a_broken_file_is_refused_and_nothing_is_written(self):
        self.source.write_text("<svg>", encoding="utf-8")
        with self.assertRaisesRegex(g.UserError, "not valid XML"):
            nodes.save_svg(self.ctx, file=self.value(self.source), filename_prefix="logo")
        self.assertFalse((self.dir / "out").exists())
        with self.assertRaisesRegex(g.UserError, "does not exist"):
            nodes.load_svg(self.ctx, file=self.value(self.dir / "none.svg"))

    def test_text_becomes_a_file(self):
        made = nodes.svg_from_text(self.ctx, text="```\n<svg width='4' height='4'/>\n```")["file"]
        self.assertIn("http://www.w3.org/2000/svg", Path(made.path).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
