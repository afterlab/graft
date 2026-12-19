"""The freeze of 0.1.x (tools/freeze.py): each rule is broken on purpose in a copy of the real snapshots, and what may be added is added.

The comparison of the snapshots with the code itself is a step of CI (checks.yml), not a test here."""

from __future__ import annotations

import contextlib
import copy
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest import mock

TOOLS = Path(__file__).resolve().parents[3] / "tools"
sys.path.insert(0, str(TOOLS))
import freeze  # noqa: E402
import freeze_rules as rules  # noqa: E402

FROZEN = freeze.frozen()


class Case(unittest.TestCase):
    part = ""

    def after(self, change) -> list[rules.Break]:
        """What is broken when `change` is made to what the code has now."""
        now = copy.deepcopy(FROZEN[self.part])
        change(now)
        return freeze.compare(FROZEN, {self.part: now})[0]

    def breaks(self, change, *said: str) -> None:
        """Exactly one thing breaks, and the report says what, whom and what to do."""
        found = self.after(change)
        self.assertEqual(len(found), 1, [str(b) for b in found])
        text = str(found[0])
        self.assertTrue(found[0].who and found[0].how)
        for part in said:
            self.assertIn(part, text)

    def fine(self, change) -> None:
        self.assertEqual([str(b) for b in self.after(change)], [])


class Nodes(Case):
    part = "nodes"

    def on(self, node: str, change, version: str | None = None, pack: str = "graft.core"):
        """A change of one node, under the next minor version or `version`."""

        def apply(now: dict[str, Any]) -> None:
            spec = now[pack].pop(f"{node}@1")
            major, minor = spec["version"].split(".")
            spec["version"] = version or f"{major}.{int(minor) + 1}"
            change(spec)
            now[pack][f"{node}@{spec['version'].split('.')[0]}"] = spec

        return apply

    def port(self, node: str, name: str, version: str | None = None, pack: str = "graft.core", **values: Any):
        """New values of one input; None drops a key."""

        def change(spec: dict[str, Any]) -> None:
            spec["inputs"][name] = {k: v for k, v in (spec["inputs"][name] | values).items() if v is not None}

        return self.on(node, change, version, pack)

    def test_nothing_changed(self):
        self.fine(lambda now: None)

    def test_a_pack_or_a_node_that_is_gone(self):
        self.breaks(lambda now: now.pop("graft.flow"), "graft.flow: the pack is gone")
        self.breaks(lambda now: now["graft.core"].pop("Sampler@1"), "graft.core/Sampler@1: the node is gone", "workflows", "was=['Sampler']")

    def test_a_renamed_node_needs_its_old_id(self):
        def rename(was: list[str]):
            def apply(now):
                spec = now["graft.core"].pop("Sampler@1")
                now["graft.core"]["Denoise@1"] = spec | {"version": "1.90", "aliases": was}

            return apply

        self.breaks(rename([]), "the node is gone")
        self.fine(rename(["Sampler"]))

    def test_a_former_id_stays(self):
        pack, key, spec = next((p, k, n) for p, nodes in FROZEN["nodes"].items() for k, n in nodes.items() if n.get("aliases"))
        self.breaks(lambda now: now[pack][key].pop("aliases"), f"its former id {spec['aliases'][0]!r} is no longer understood")

    def test_a_deprecated_node_stays(self):
        self.assertTrue(FROZEN["nodes"]["graft.media"]["SaveAudio@1"]["deprecated"])
        self.breaks(lambda now: now["graft.media"].pop("SaveAudio@1"), "the node is gone")
        self.fine(self.on("Sampler", lambda s: s.update(deprecated=True)))

    def test_an_input_that_is_gone_or_renamed(self):
        def rename(spec, was=()):
            spec["inputs"]["guidance_scale"] = spec["inputs"].pop("cfg") | {"aliases": list(was)}

        self.breaks(self.on("Sampler", lambda s: s["inputs"].pop("cfg")), "graft.core/Sampler@1 input cfg: it is gone", "was=['cfg']")
        self.breaks(self.on("Sampler", rename), "input cfg: it is gone")
        self.fine(self.on("Sampler", lambda s: rename(s, ["cfg"])))

    def test_a_former_input_name_stays(self):
        pack, key, name = next((p, k, i) for p, nodes in FROZEN["nodes"].items() for k, n in nodes.items() for i, v in n.get("inputs", {}).items() if v.get("aliases"))
        self.breaks(lambda now: now[pack][key]["inputs"][name].pop("aliases"), f"input {name}", "is no longer understood")

    def test_an_input_type(self):
        self.breaks(self.port("Sampler", "steps", type="String"), "the type changed from Int to String")
        self.breaks(self.port("Sampler", "cfg", type="Int"), "the type changed from Float to Int")
        self.fine(self.port("Sampler", "steps", type="Float"))

    def test_which_types_are_wider(self):
        for old, new in [("File<image/png>", "File<image/*>"), ("File<image/*>", "File<*/*>"), ("List<Int>", "List<Float>"), ("Model<flux1.dev>", "Model<flux1>"),
                         ("Model<A: flux1>", "Model<A>"), ("Int", "Seed")]:
            with self.subTest(old=old, new=new):
                self.assertTrue(rules.wider_port_type(old, new))
                self.assertFalse(rules.wider_port_type(new, old))
        for old, new in [("Image", "Mask"), ("Image", "List<Image>"), ("Model<A>", "Model<B>"), ("Model<flux1>", "Model<flux10>"), ("ModelFile<lora>", "ModelFile<vae>")]:
            with self.subTest(old=old, new=new):
                self.assertFalse(rules.wider_port_type(old, new))

    def test_a_default(self):
        self.breaks(self.port("Sampler", "steps", default=30), "the default changed from 28 to 30", "add_input writes the old default")
        self.breaks(self.port("Sampler", "steps", default=None), "the default changed from 28 to None")
        self.breaks(self.port("Sampler", "negative", optional=None), "it must be given now")
        self.fine(self.port("Sampler", "negative", optional=None, default=1))

    def test_choices(self):
        choices = FROZEN["nodes"]["graft.core"]["Sampler@1"]["inputs"]["scheduler"]["choices"]
        less = [c for c in choices if c != "karras"]
        self.breaks(self.port("Sampler", "scheduler", choices=less), "the choice 'karras' is gone", "choices_were")
        self.breaks(self.port("Sampler", "scheduler", choices=[*less, "karras_rho7"]), "the choice 'karras' is gone")
        self.fine(self.port("Sampler", "scheduler", choices=[*less, "karras_rho7"], choice_aliases={"karras": "karras_rho7"}))
        self.fine(self.port("Sampler", "scheduler", choices=[*choices, "new"]))
        self.breaks(self.port("CustomSigmas", "text", choices=["a"]), "only listed choices are taken now")

    def test_a_former_choice_stays(self):
        pack, key, name = next((p, k, i) for p, nodes in FROZEN["nodes"].items() for k, n in nodes.items() for i, v in n.get("inputs", {}).items() if v.get("choice_aliases"))
        found = self.after(lambda now: now[pack][key]["inputs"][name].pop("choice_aliases"))
        self.assertTrue(found and all("former choice" in b.what for b in found))

    def test_limits(self):
        self.breaks(self.port("Sampler", "steps", max=100), "the largest value went down from 200")
        self.breaks(self.port("Sampler", "steps", min=2), "the smallest value went up from 1")
        self.fine(self.port("Sampler", "steps", min=None, max=500))
        self.breaks(self.port("CustomSigmas", "text", regex="[0-9]+"), "the pattern its text must match changed")
        self.breaks(self.port("Sampler", "steps", link_only=True), "a typed value is no longer taken")
        self.breaks(self.port("Sampler", "steps", const_only=True), "a connection is no longer taken")
        self.breaks(self.port("Sampler", "model", requires=["edit"]), "what is connected must now have ['edit']")

    def test_files_an_input_takes(self):
        pack, key, name, port = next((p, k, i, v) for p, nodes in FROZEN["nodes"].items() for k, n in nodes.items() for i, v in n["inputs"].items() if len(v.get("extensions", [])) > 1)
        node = key.partition("@")[0]
        self.breaks(self.port(node, name, pack=pack, extensions=port["extensions"][1:]), "files it took are refused now", port["extensions"][0])
        self.fine(self.port(node, name, pack=pack, extensions=[*port["extensions"], ".new"]))

    def test_how_many_items_a_list_takes(self):
        self.breaks(self.port("MakeList", "items", pack="graft.std", variadic=[2, None]), "how many items it takes changed from [1, None] to [2, None]")
        self.breaks(self.port("MakeList", "items", pack="graft.std", variadic=[1, 8]), "how many items")
        self.fine(self.port("MakeList", "items", pack="graft.std", variadic=[0, None]))

    def test_what_auto_means_for_a_model(self):
        pack, key, name, port = next((p, k, i, v) for p, nodes in FROZEN["nodes"].items() for k, n in nodes.items() for i, v in n.get("inputs", {}).items() if v.get("arch_defaults"))
        arch = next(iter(port["arch_defaults"]))
        self.breaks(self.port(key.partition("@")[0], name, pack=pack, arch_defaults=port["arch_defaults"] | {arch: 7}), f"what auto means for {arch} changed")
        self.fine(self.port(key.partition("@")[0], name, pack=pack, arch_defaults=port["arch_defaults"] | {"new": 7}))

    def test_a_new_input(self):
        self.breaks(self.on("Sampler", lambda s: s["inputs"].update(eta={"type": "Float"})), "input eta: a new input that must be given")
        self.fine(self.on("Sampler", lambda s: s["inputs"].update(eta={"type": "Float", "default": 0.0})))
        self.fine(self.on("Sampler", lambda s: s["inputs"].update(eta={"type": "Float", "optional": True})))

    def test_something_new_raises_the_minor_version(self):
        version = FROZEN["nodes"]["graft.core"]["Sampler@1"]["version"]
        self.breaks(self.on("Sampler", lambda s: s["inputs"].update(eta={"type": "Float", "default": 0.0}), version), "under the same version", "raise it to 1.")
        self.breaks(self.on("CropToMask", lambda s: None, "1.0") if version == "1.0" else self.on("Sampler", lambda s: None, "1.0"), "the version went down")

    def test_one_of_a_group_must_be_given(self):
        self.breaks(self.on("Canny", lambda s: s.update(require_any=[["low", "high"]]), pack="graft.control"), "one of ['low', 'high'] must be given now")
        self.fine(self.on("RandomChoice", lambda s: s.pop("require_any"), pack="graft.std"))

    def test_outputs(self):
        self.breaks(self.on("Sampler", lambda s: s["outputs"].pop("latent")), "output latent: it is gone", "was=['latent']")
        self.breaks(self.on("Sampler", lambda s: s["outputs"].update(latent={"type": "Image"})), "output latent: the type changed")
        self.fine(self.on("Sampler", lambda s: s["outputs"].update(samples=s["outputs"].pop("latent") | {"aliases": ["latent"]})))
        self.fine(self.on("Sampler", lambda s: s["outputs"].update(sigmas={"type": "String"})))
        self.breaks(self.on("SaveImage", lambda s: s.pop("output_node")), "a run skips it")

    def test_what_a_type_may_be(self):
        self.breaks(self.on("Compare", lambda s: s["type_params"].update(T={"one_of": ["Int"]}), pack="graft.std"), "type T: what it may be changed")
        self.breaks(self.on("Map", lambda s: s.pop("ports_from"), pack="graft.flow"), "the subgraphs its ports come from changed")

    def test_a_new_major_needs_a_migration_that_covers_the_change(self):
        def steps(migrations):
            def change(spec):
                spec["inputs"]["steps"]["default"] = 30
                spec["migrations"] = migrations

            return self.on("Sampler", change, "2.0")

        add = {"op": "add_input", "name": "steps", "value": 28}
        self.breaks(steps([]), "after its migration to 2.0: the default changed from 28 to 30")
        self.breaks(steps([{"from": 1, "ops": [add | {"value": 20}]}]), "the migration writes 20, but the old default was 28")
        self.fine(steps([{"from": 1, "ops": [add]}]))

    def test_what_a_migration_can_do(self):
        def change(spec):
            spec["inputs"]["guidance_scale"] = spec["inputs"].pop("cfg")
            spec["inputs"].pop("denoise")
            spec["inputs"]["eta"] = {"type": "Float"}
            spec["outputs"]["samples"] = spec["outputs"].pop("latent")
            spec["inputs"]["scheduler"]["choices"] = ["k" if c == "karras" else c for c in spec["inputs"]["scheduler"]["choices"]]
            spec["migrations"] = [{"from": 1, "ops": ops}]

        ops = [{"op": "rename_input", "from": "cfg", "to": "guidance_scale"}, {"op": "remove_input", "name": "denoise"}, {"op": "add_input", "name": "eta", "value": 0.0},
               {"op": "rename_output", "from": "latent", "to": "samples"}, {"op": "map_value", "input": "scheduler", "map": {"karras": "k"}}]
        self.fine(self.on("Sampler", change, "2.0"))
        for missing in range(len(ops)):
            with self.subTest(missing=ops[missing]["op"]):
                kept, ops[missing:missing + 1] = ops[missing], []
                self.assertEqual(len(self.after(self.on("Sampler", change, "2.0"))), 1)
                ops.insert(missing, kept)

    def test_a_migration_to_another_node(self):
        def retype(to):
            def apply(now):
                spec = now["graft.core"].pop("ImageBatch@1")
                now["graft.core"]["JoinImages@1"] = spec | {"version": "1.0"}
                now["graft.core"]["ImageBatch@2"] = {"version": "2.0", "migrations": [{"from": 1, "ops": [{"op": "retype", "to": to}]}]}

            return apply

        self.fine(retype("graft.core@1.0/JoinImages"))
        self.breaks(retype("graft.core@1.0/Nowhere"), "which does not exist")

    def test_a_migration_of_the_alphas_stays(self):
        def migrate(now):
            now["graft.core"]["Sampler@1"]["migrations"] = [{"from": 0, "ops": []}]

        old = {"nodes": copy.deepcopy(FROZEN["nodes"])}
        migrate(old["nodes"])
        [found] = freeze.compare(old, {"nodes": FROZEN["nodes"]})[0]
        self.assertIn("the migration from version 0 is gone", found.what)


class Packs(Case):
    part = "packs"

    def test_names_that_workflows_and_plugins_hold(self):
        self.breaks(lambda now: now["graft.core"]["archs"].remove("flux1.dev"), "graft.core architecture flux1.dev: it is gone")
        self.breaks(lambda now: now["graft.core"]["types"].remove("graft.core.crop"), "type graft.core.crop: it is gone")
        self.breaks(lambda now: [p["model_kinds"].remove("tts") for p in now.values() if "tts" in p["model_kinds"]], "model kind tts")
        self.fine(lambda now: (now["graft.core"]["archs"].remove("flux1.dev"), now["graft.flux2"]["archs"].append("flux1.dev")))


class Categories(Case):
    part = "categories"

    def test_a_path_stays_and_its_label_may_change(self):
        self.breaks(lambda now: now.pop("image/size"), "category image/size: it is gone", "plugins")
        self.fine(lambda now: now.update({"image/size": "Sizes", "image/new": "New"}))


class Api(Case):
    part = "sdk"

    def call(self, name: str, *, module: str = "graft_core.toolkit.audio", **params: str | None):
        """New text of arguments of a function; None drops one, a new one goes to the end."""

        def apply(now):
            args = now[module][name]["def"]
            args.update({k: v for k, v in params.items() if v is not None})
            for gone in (k for k, v in params.items() if v is None):
                del args[gone]

        return apply

    def test_a_name_that_is_gone(self):
        self.breaks(lambda now: now["graft"].pop("residency_input"), "graft.residency_input: it is gone", "plugins", "graft.deprecated")
        self.breaks(lambda now: now["graft"]["Context"]["members"].pop("progress"), "graft.Context.progress: it is gone")
        self.breaks(lambda now: now["graft"].update(seed={"value": 1}), "it was a def and is something else now")

    def test_a_type_that_only_comes_out_of_a_function(self):
        report = FROZEN["sdk"][rules.REACHED]["LoadReport"]
        self.assertIn("ignored", report["new"])
        self.breaks(lambda now: now[rules.REACHED]["LoadReport"]["new"].pop("ignored"), "LoadReport: the argument ignored is gone")
        self.breaks(lambda now: now[rules.REACHED].pop("LoadReport"), "LoadReport: it is gone")

        def exported(now):
            now["graft_core.toolkit.weights"]["LoadReport"] = now[rules.REACHED].pop("LoadReport")

        self.fine(exported)

    def test_arguments(self):
        self.breaks(self.call("gain", db=None), "the argument db is gone")
        self.breaks(self.call("gain", db="str"), "the argument db: the type changed from float to str")
        self.breaks(self.call("gain", clip="bool"), "the new argument clip must be given")
        self.breaks(self.call("mix", prevent_clip="bool"), "the argument prevent_clip must be given now")
        self.breaks(self.call("mix", prevent_clip="bool = False"), "the default changed from True to False")
        self.fine(self.call("gain", db="float | None = None", clip="bool = False"))

    def test_the_place_of_an_argument(self):
        def put_first(now):
            fn = now["graft_core.toolkit.audio"]["gain"]
            fn["def"] = {"clip": "bool = False", **fn["def"]}

        def by_keyword(now):
            fn = now["graft_core.toolkit.audio"]["gain"]
            fn["def"] = {"x": fn["def"]["x"], "*": "", "db": fn["def"]["db"]}

        found = [b.what for b in self.after(put_first)]
        self.assertEqual(found, ["the argument x: it moved from place 1 to 2", "the argument db: it moved from place 2 to 3"])
        self.breaks(by_keyword, "the argument db: it is taken by keyword only now")

    def test_what_comes_back(self):
        self.breaks(lambda now: now["graft_core.toolkit.audio"]["gain"].update(returns="np.ndarray"), "what it returns changed from torch.Tensor to np.ndarray")
        self.breaks(lambda now: now["graft_core.toolkit.audio"]["integrated_loudness"].update(returns="float | None"), "what it returns changed")
        self.fine(lambda now: now["graft_core.toolkit.audio"]["fit_audio"].update(returns="AudioValue"))

    def test_classes(self):
        self.breaks(lambda now: now["graft"]["ModelLoadError"].update({"class": ["Exception"]}), "it is no GraftError any more")
        self.breaks(lambda now: now["graft"]["AudioValue"]["new"].update(name="str"), "the new argument name must be given")
        self.breaks(lambda now: now["graft"]["AudioValue"]["new"].update(sample_rate="int | None"), "graft.AudioValue.sample_rate: its type changed from int to int | None")
        self.breaks(lambda now: now["graft"]["Context"]["members"].update(node_path={"type": "str | None"}), "its type changed from str to str | None")
        self.fine(lambda now: now["graft"]["AudioValue"]["new"].update(name="str = ''"))

    def test_constants(self):
        self.breaks(lambda now: now["graft"]["RESIDENCY"]["value"].remove("auto"), "its value changed")
        self.breaks(lambda now: now["graft"]["REGIONAL"].update(value="other"), "its value changed from 'regional' to 'other'")
        self.fine(lambda now: now["graft"]["RESIDENCY"]["value"].append("new"))

    def test_which_types_are_wider(self):
        for old, new in [("str", "str | Path"), ("'torch.Tensor'", "'torch.Tensor' | None"), ("g.AudioValue", "AudioValue"), ("list[int]", "Sequence[int]"), ("int", "float"),
                         ("Literal['a']", "Literal['a', 'b']"), ("dict[str, int]", "Any"), ("Optional[int]", "int | str | None")]:
            with self.subTest(old=old, new=new):
                self.assertTrue(rules.wider(old, new))
        for old, new in [("str | Path", "str"), ("list[int]", "list[str]"), ("Sequence[int]", "list[int]"), ("Any", "int"), ("Callable[[int], int]", "Callable[[int, int], int]")]:
            with self.subTest(old=old, new=new):
                self.assertFalse(rules.wider(old, new))


class Formats(Case):
    part = "formats"

    def test_fields(self):
        def field(kind: str, name: str, **values):
            return lambda now: now["types"][kind]["fields"].setdefault(name, {}).update(values)

        self.breaks(lambda now: now["types"]["GraphDoc"]["fields"].pop("banks"), "format GraphDoc banks: it is gone", "serde(rename)")
        self.breaks(field("GraphDoc", "banks", required=True), "it must be given now")
        self.breaks(field("GraphDoc", "owner", type="string", required=True), "format GraphDoc owner: a new one that must be given")
        self.breaks(field("GraphDoc", "id", type="integer"), "the type changed from string to integer")
        self.breaks(field("ImplSpec", "priority", default=1), "what leaving it out means changed from 0 to 1")
        self.fine(field("GraphDoc", "owner", type="string"))
        self.fine(field("GraphDoc", "id", type="string | integer"))

    def test_types_values_and_forms(self):
        self.breaks(lambda now: now["types"].pop("Interface"), "format Interface: it is gone")
        self.breaks(lambda now: now["types"]["NodeMode"]["values"].remove("muted"), "the value 'muted' is gone")
        self.breaks(lambda now: now["types"]["EditOp"]["variants"].pop("connect"), "format EditOp connect: it is gone")
        self.breaks(lambda now: now["types"]["EditOp"]["variants"]["connect"].pop("from"), "format EditOp connect from: it is gone")
        self.breaks(lambda now: now["versions"].update(graph=2), "graph version: it changed from 1 to 2")
        self.fine(lambda now: now["types"]["NodeMode"]["values"].append("new"))


class Tools(Case):
    part = "mcp"

    def test_tools_and_their_arguments(self):
        self.breaks(lambda now: now.pop("run"), "MCP tool run: it is gone", "agents")
        self.breaks(lambda now: now["run"].pop("wait"), "MCP tool run argument wait: it is gone")
        self.breaks(lambda now: now["run"]["wait"].update(default=True), "what leaving it out means changed from False to True")
        self.breaks(lambda now: now["run"]["count"].update(max=10), "the largest value went down")
        self.breaks(lambda now: now["run"].update(seed={"type": "integer", "required": True}), "a new one that must be given")
        self.breaks(lambda now: now["set_selection"]["op"].update(type=now["set_selection"]["op"]["type"].replace('"toggle" | ', "")), "the type changed")
        self.fine(lambda now: now.update(new={"a": {"type": "string", "required": True}}))


class Commands(Case):
    part = "commands"

    def arg(self, command: str, name: str, **values: Any):
        return lambda now: now[command]["args"].setdefault(name, {"value": False}).update(values)

    def test_commands(self):
        def rename(now, aliases=()):
            now["graft check"] = now.pop("graft validate") | {"aliases": list(aliases)}

        self.breaks(lambda now: now.pop("graft validate"), "graft validate: the command is gone", "scripts")
        self.breaks(rename, "graft validate: the command is gone")
        self.fine(lambda now: rename(now, ["validate"]))

    def test_options(self):
        def rename(now, **kept):
            now["graft plugin add"]["args"]["--assume-yes"] = {"value": False, **kept}
            del now["graft plugin add"]["args"]["--yes"]

        self.breaks(lambda now: now["graft run"]["args"].pop("--headless"), "graft run --headless: it is gone")
        self.breaks(lambda now: rename(now, short="-y"), "graft plugin add --yes: --yes is no longer understood")
        self.breaks(lambda now: rename(now, aliases=["--yes"]), "-y is no longer understood")
        self.fine(lambda now: rename(now, short="-y", aliases=["--yes"]))
        self.breaks(self.arg("graft run", "--headless", value=True), "it takes a value now")
        self.breaks(self.arg("graft run", "--input", many=False), "it can be given only once now")
        self.breaks(self.arg("graft run", "--out", required=True), "it must be given now")
        self.breaks(self.arg("graft run", "--count", default="2"), "the default changed from 1 to 2")
        self.breaks(self.arg("graft run", "--cache", choices=["use", "off"]), "no longer taken: refresh")
        self.breaks(self.arg("graft run", "--why", value=True, required=True), "a new argument that must be given")
        self.fine(self.arg("graft run", "--why", value=True))

    def test_arguments_by_place(self):
        def put_first(now):
            args = now["graft graph export"]["args"]
            args["<GRAPH>"]["place"], args["<OUT>"]["place"] = 2, 1

        self.assertEqual({b.what for b in self.after(put_first)}, {"it moved to another place"})
        self.breaks(lambda now: now["graft validate"]["args"].pop("<GRAPH>"), "graft validate <GRAPH>: it is gone")
        self.fine(lambda now: now["graft validate"]["args"].update({"<FILE>": now["graft validate"]["args"].pop("<GRAPH>")}))


class Snapshots(unittest.TestCase):
    def test_every_part_is_frozen(self):
        self.assertEqual(set(FROZEN), set(rules.RULES))
        self.assertEqual({p for parts in freeze.PARTS.values() for p in parts}, set(rules.RULES))
        self.assertTrue(all(FROZEN.values()))

    def test_the_files_are_as_the_tool_writes_them(self):
        with tempfile.TemporaryDirectory() as folder:
            freeze.write(FROZEN, Path(folder))
            self.assertEqual(freeze.frozen(Path(folder)), FROZEN)
            for path in Path(folder).rglob("*.json"):
                self.assertEqual(path.read_bytes(), (freeze.SNAPSHOTS / path.relative_to(folder)).read_bytes(), path.name)

    def test_an_update_adds_and_never_takes_away(self):
        now = copy.deepcopy(FROZEN["nodes"])
        spec = now["graft.core"]["Sampler@1"]
        spec["version"] = "1.90"
        spec["inputs"]["eta"] = {"type": "Float", "default": 0.0}
        spec["inputs"]["guidance_scale"] = spec["inputs"].pop("cfg") | {"aliases": ["cfg"]}
        spec["inputs"]["scheduler"]["choices"].insert(0, "new")
        spec["inputs"]["steps"]["max"] = 500
        broken, extra = freeze.compare(FROZEN, {"nodes": now})
        self.assertEqual((broken, len(extra)), ([], 5))
        kept = rules.merged(FROZEN["nodes"], now)
        entry = kept["graft.core"]["Sampler@1"]
        self.assertEqual(entry["inputs"]["cfg"], FROZEN["nodes"]["graft.core"]["Sampler@1"]["inputs"]["cfg"])
        self.assertIn("eta", entry["inputs"])
        self.assertEqual(entry["inputs"]["steps"]["max"], 500)
        self.assertEqual(entry["version"], "1.90")
        # Nothing of the old snapshot is lost, and the code as it is now has nothing new left.
        self.assertEqual(freeze.compare(FROZEN, {"nodes": kept})[0], [])
        self.assertEqual(freeze.compare({"nodes": kept}, {"nodes": now}), ([], []))

    def test_a_later_edit_of_the_snapshots_is_compared_with_the_release(self):
        with tempfile.TemporaryDirectory() as folder:
            origin, clone = Path(folder) / "origin", Path(folder) / "clone"

            def git(*args: str, at: Path = origin) -> None:
                subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.com", *args], cwd=at, check=True, capture_output=True)

            snapshots = freeze.SNAPSHOTS.relative_to(freeze.ROOT)
            origin.mkdir()
            git("init", "-q")
            freeze.write({"categories": {"image": "Image", "mask": "Mask"}}, origin / snapshots)
            git("add", ".")
            git("commit", "-qm", "0.1.0")
            git("tag", "v0.1.0-alpha.9")
            git("clone", "-q", "--no-tags", str(origin), str(clone))
            with mock.patch.multiple(freeze, ROOT=clone, SNAPSHOTS=clone / snapshots), contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(freeze.main(["released"]), 0, "an alpha freezes nothing")
                git("tag", "v0.1.0")
                git("tag", "v0.1.1")
                self.assertEqual(freeze.last_release(), "v0.1.1")
                git("commit", "-q", "--allow-empty", "-m", "after the release", at=clone)
                freeze.write({"categories": {"image": "Pictures", "mask": "Mask", "new": "New"}}, clone / snapshots)
                self.assertEqual(freeze.main(["released"]), 0)
                freeze.write({"categories": {"image": "Image"}}, clone / snapshots)
                self.assertEqual(freeze.main(["released"]), 1)


if __name__ == "__main__":
    unittest.main()
