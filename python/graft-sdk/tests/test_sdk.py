"""The SDK itself: errors, deprecation notices, what `sink()` gives, and how ports and nodes are declared."""

from __future__ import annotations

import logging
import unittest

import graft as g
from graft import decl, deprecation, preview


class Errors(unittest.TestCase):
    def test_one_base_for_every_error_a_node_raises_and_not_for_cancel(self):
        for kind in (g.UserError, g.Dependency, g.ModelLoadError, g.Unsupported):
            self.assertTrue(issubclass(kind, g.GraftError), kind)
        self.assertFalse(issubclass(g.Cancelled, g.GraftError))


class Exports(unittest.TestCase):
    def test_every_public_name_is_there_and_once(self):
        self.assertEqual(len(set(g.__all__)), len(g.__all__))
        for name in g.__all__:
            self.assertTrue(hasattr(g, name), name)

    def test_names_plugins_imported_before_still_import(self):
        from graft import Bundle, declarations, opaque_classes  # noqa: F401


class Notices(unittest.TestCase):
    def setUp(self):
        deprecation._TOLD.clear()
        self.addCleanup(deprecation._TOLD.clear)

    def call_from(self, plugin: str, code: str, **names):
        """Runs `code` as a module of `plugin` would."""
        exec(compile(code, plugin, "exec"), {"__name__": plugin + ".nodes", **names})

    def test_once_per_plugin_and_name(self):
        def old():
            g.deprecated("old()", "new()")

        # `old` is this module's, whose package is skipped, so the notice names its caller.
        with self.assertLogs("graft.sdk", logging.WARNING) as logs:
            self.call_from("one_plugin", "old(); old()", old=old)
            self.call_from("other_plugin", "old()", old=old)
        self.assertEqual([r.getMessage() for r in logs.records],
                         ["one_plugin uses old(), which is deprecated: use new()", "other_plugin uses old(), which is deprecated: use new()"])

    def test_sink_is_read_by_attribute_and_still_as_a_dict(self):
        sink = g.Sink(output_dir="/out", filename_prefix="a", model_roots=("/models",))
        self.assertEqual((sink.output_dir, sink.filename_prefix, sink.manifest_json, sink.model_roots), ("/out", "a", "", ("/models",)))
        with self.assertLogs("graft.sdk", logging.WARNING) as logs:
            self.call_from("old_plugin", "assert sink['output_dir'] == '/out' and sink['output_dir'] and sink.get('nothing', 5) == 5", sink=sink)
        self.assertEqual(len(logs.records), 2)
        self.assertIn("use ctx.sink().output_dir", logs.records[0].getMessage())
        with self.assertRaises(KeyError), self.assertLogs("graft.sdk"):
            sink["nothing"]


class Ports(unittest.TestCase):
    def test_only_the_first_arguments_are_positional(self):
        self.assertEqual(g.In("steps", "Int", 20).spec()["default"], 20)
        with self.assertRaises(TypeError):
            g.In("steps", "Int", 20, True)
        with self.assertRaises(TypeError):
            g.Out("image", "Image", "Picture")

    def test_regex_and_output_description_are_written(self):
        self.assertEqual(g.In("tag", "String", regex="[a-z]+").spec()["constraints"], {"regex": "[a-z]+"})
        self.assertEqual(g.Out("image", "Image", description="The picture.").spec(), {"name": "image", "ty": "Image", "description": "The picture."})
        self.assertNotIn("description", g.Out("image", "Image").spec())

    def test_require_any_is_written_only_when_given(self):
        def make(**kw):
            before = len(decl._REGISTRY)
            self.addCleanup(lambda: decl._REGISTRY.__delitem__(slice(before, None)))

            @g.node(id="N", title="N", category="test", inputs=[g.In("a", "Int", optional=True), g.In("b", "Int", optional=True)], **kw)
            def n(ctx, *, a=None, b=None):
                return {}

            return n.__graft_spec__

        self.assertEqual(make(require_any=[("a", "b")])["require_any"], [["a", "b"]])
        self.assertNotIn("require_any", make())

    def test_live_is_written_only_when_given_and_only_for_plain_values(self):
        self.assertIs(g.In("mood", "String", live=True).spec()["live"], True)
        for port in (g.In("mood", "String"), g.In("mood", "String", live=False)):
            self.assertNotIn("live", port.spec())
        for ty, more in (("Image", {}), ("Seed", {}), ("Int", {"link_only": True}), ("Int", {"lazy": True}), ("Int", {"variadic": True})):
            with self.assertRaisesRegex(ValueError, "input x: only a plain Bool, Int, Float, String input can be live"):
                g.In("x", ty, live=True, **more).spec()

    def test_rows_is_called_on_the_class(self):
        self.assertEqual(g.w.rows(g.w.row_toggle("on"))["repeat_rows"]["columns"][0]["name"], "on")
        self.assertIsInstance(vars(decl.w)["rows"], staticmethod)


class Machine(unittest.TestCase):
    def test_ram(self):
        ram = g.ram_info()
        self.assertGreater(ram.total, 1 << 28)
        self.assertTrue(0 < ram.free <= ram.total)

    def test_latent_pictures_need_the_worker(self):
        saved = preview._render
        self.addCleanup(lambda: preview.__dict__.__setitem__("_render", saved))
        preview._render = None
        with self.assertRaises(g.Unsupported):
            g.latent_rgb(None)


if __name__ == "__main__":
    unittest.main()
