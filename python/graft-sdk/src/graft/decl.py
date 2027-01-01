"""Node declarations. The decorator only records a declaration; importing a plugin has no other
side effects. The JSON produced here is exactly the Rust `NodeSpec` (protocol/plugin-manifest.schema.json).
"""

from __future__ import annotations

from dataclasses import KW_ONLY, dataclass, field
from typing import Any, Callable

_REGISTRY: list[dict[str, Any]] = []


def _is_empty(v: Any) -> bool:
    """None, False and empty containers are "not set". Compared by identity and type: `0 == False` in
    Python, but a zero `min`, `max`, `step` or default is a real value and must stay."""
    return v is None or v is False or (isinstance(v, (list, dict)) and not v)


def _drop_empty(d: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not _is_empty(v) or k == "default"}


@dataclass
class In:
    """An input port. `ty` is a type expression in text form (`Model<A>`, `Float`, `List<Image>`)."""

    name: str
    ty: str
    default: Any = None
    _: KW_ONLY
    optional: bool = False
    label: str | None = None
    description: str | None = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] | None = None
    regex: str | None = None  # what a String must match
    multiline: bool = False
    extensions: list[str] | None = None
    widget: dict[str, Any] | None = None
    advanced: bool = False
    lazy: bool = False
    link_only: bool = False
    const_only: bool = False
    variadic: tuple[int, int | None] | None = None
    requires: list[str] | None = None
    arch_defaults: dict[str, Any] | None = None
    was: list[str] | None = None  # names this input had before: saved values and links under one come here
    choices_were: dict[str, str] | None = None  # {what a choice was called before: the choice it is now}
    # The app adds the families of installed plugins to the choices: "latent" (an image or a video latent), "text_encoder", "vae" (arch_spec)
    arch_choices: str | None = None
    # The app adds what installed plugins bring to the choices: "samplers" (graft_core.toolkit.sampling.register_sampler)
    plugin_choices: str | None = None

    def spec(self) -> dict[str, Any]:
        constraints = _drop_empty(
            {
                "min": self.min,
                "max": self.max,
                "step": self.step,
                "choices": self.choices or [],
                "choice_aliases": self.choices_were or {},
                "arch_choices": self.arch_choices,
                "plugin_choices": self.plugin_choices,
                "regex": self.regex,
                "multiline": self.multiline,
                "extensions": self.extensions or [],
            }
        )
        widget = self.widget
        if widget is None and self.choices:
            widget = w.select()
        out = {
            "name": self.name,
            "ty": self.ty,
            "label": self.label,
            "description": self.description,
            "optional": self.optional,
            "lazy": self.lazy,
            "link_only": self.link_only,
            "const_only": self.const_only,
            "advanced": self.advanced,
            "constraints": constraints,
            "widget": widget,
            "variadic": {"min": self.variadic[0], "max": self.variadic[1]} if self.variadic else None,
            "requires": self.requires or [],
            "arch_defaults": self.arch_defaults or {},
            "aliases": self.was or [],
        }
        out = _drop_empty(out)
        out["constraints"] = constraints
        if self.default is not None:
            out["default"] = self.default
        else:
            out.pop("default", None)
        return out


@dataclass
class Out:
    """An output port."""

    name: str
    ty: str
    _: KW_ONLY
    label: str | None = None
    description: str | None = None
    caps_from: str | None = None  # the model file input whose capabilities this output has
    was: list[str] | None = None  # names this output had before
    # The settings with which the node gives this output: {a choice input: one of its values, or a list of them}; all must hold. None: always.
    when: dict[str, str | list[str]] | None = None

    def spec(self) -> dict[str, Any]:
        when = {name: [values] if isinstance(values, str) else list(values) for name, values in (self.when or {}).items()}
        return _drop_empty({"name": self.name, "ty": self.ty, "label": self.label, "description": self.description,
                            "caps_from": self.caps_from, "aliases": self.was or [], "when": when})


class w:
    """The closed set of app-provided widget kinds."""

    @staticmethod
    def slider(log: bool = False) -> dict[str, Any]:
        return {"slider": {"log": log}}

    @staticmethod
    def number() -> dict[str, Any]:
        return {"number": {}}

    @staticmethod
    def text() -> dict[str, Any]:
        return {"text": {}}

    @staticmethod
    def prompt() -> dict[str, Any]:
        return {"prompt": {}}

    @staticmethod
    def select() -> dict[str, Any]:
        return {"select": {}}

    @staticmethod
    def toggle() -> dict[str, Any]:
        return {"toggle": {}}

    @staticmethod
    def seed() -> dict[str, Any]:
        return {"seed": {}}

    @staticmethod
    def color(alpha: bool = False) -> dict[str, Any]:
        return {"color": {"alpha": alpha}}

    @staticmethod
    def image() -> dict[str, Any]:
        return {"image": {}}

    @staticmethod
    def mask_painter(image_port: str | None = None) -> dict[str, Any]:
        return {"mask_painter": {"image_port": image_port}}

    @staticmethod
    def curve(channels: str = "master") -> dict[str, Any]:
        return {"curve": {"channels": channels}}

    @staticmethod
    def pose(image_port: str | None = None) -> dict[str, Any]:
        """OpenPose keypoint JSON on a `String` port, edited over the image `image_port` holds."""
        return {"pose": {"image_port": image_port}}

    @staticmethod
    def bbox(image_port: str | None = None, single: bool = False) -> dict[str, Any]:
        """Boxes `x0,y0,x1,y1; ...` in 0..1 on a `String` port, drawn over the image `image_port` holds."""
        return {"bbox": {"image_port": image_port, "single": single}}

    @staticmethod
    def points(image_port: str | None = None) -> dict[str, Any]:
        """Points `x,y; ...` in 0..1 on a `String` port, clicked on the image `image_port` holds."""
        return {"points": {"image_port": image_port}}

    @staticmethod
    def crop(image_port: str | None = None) -> dict[str, Any]:
        """On the `x` input of a node with `x`, `y`, `width`, `height` Int inputs: the crop drawn over `image_port`'s image."""
        return {"crop": {"image_port": image_port}}

    @staticmethod
    def file(*extensions: str) -> dict[str, Any]:
        return {"file": {"extensions": list(extensions)}}

    @staticmethod
    def model(kind: str, arch: str | tuple[str, ...] | None = None, *, arch_from: tuple[str, dict[str, str]] | None = None) -> dict[str, Any]:
        """The model picker for `kind`, filtered by `arch` (an architecture or a detected sub-type, or a tuple of the
        ones the input takes). `arch_from` = (input, {value: arch}): the filter follows that input's value (a text
        encoder's `family`)."""
        spec: dict[str, Any] = {"kind": kind, "arch": None if isinstance(arch, tuple) else arch}
        if isinstance(arch, tuple):
            spec["archs"] = list(arch)
        if arch_from:
            spec["arch_from"] = {"input": arch_from[0], "archs": dict(arch_from[1])}
        return {"model": spec}

    @staticmethod
    def video() -> dict[str, Any]:
        """`File<video/*>`: pick / drop, poster and an inline player."""
        return {"video": {}}

    @staticmethod
    def audio() -> dict[str, Any]:
        """`File<audio/*>`: pick / drop, waveform and playback."""
        return {"audio": {}}

    @staticmethod
    def folder() -> dict[str, Any]:
        """A folder, with a button that opens the folder dialog. On a `String` input of an output node: the folder it
        saves into. The engine makes it and gives it as `ctx.sink().output_dir` (empty: the outputs folder; a relative
        one is inside that), so the node never reads the input itself. On any other node: a folder the node reads; the
        engine gives a relative one as the full path inside the workflow's folder (as relative input files are)."""
        return {"folder": {}}

    @staticmethod
    def text_file(*extensions: str) -> dict[str, Any]:
        """`File<text/*>`: pick / drop and a monospace preview of the first lines."""
        return {"text_file": {"extensions": list(extensions)}}

    @staticmethod
    def abc_score() -> dict[str, Any]:
        """`String` holding ABC notation: lead sheet, click a note to select its text, audition."""
        return {"abc_score": {}}

    @staticmethod
    def time_range(audio_port: str, start: str, end: str) -> dict[str, Any]:
        """`Float` seconds (the range's start or end input): a region dragged on the waveform of the
        audio file input `audio_port` writes `start` and `end` in one edit."""
        return {"time_range": {"audio_port": audio_port, "start": start, "end": end}}

    @staticmethod
    def lyrics(max_chars: int | None = None, max_tokens: int | None = None) -> dict[str, Any]:
        """`String` of song lyrics: section tags highlighted and checked, outline, insert-section,
        character / line / estimated token counts against the model's limits."""
        return {"lyrics": {"max_chars": max_chars, "max_tokens": max_tokens}}

    @staticmethod
    def structured_caption() -> dict[str, Any]:
        """`String` music caption edited as a form (genre, BPM, key, …); the value is the composed
        `Label: value` lines (control-media.md §6)."""
        return {"structured_caption": {}}

    @staticmethod
    def rows(*columns: dict[str, Any], files: str | None = None, tags_from: str | None = None) -> dict[str, Any]:
        """Rows the user adds, removes and reorders, one cell per column (`w.row_model`, `w.row_toggle`,
        `w.row_number`). On a `String` port the value is a JSON array of row objects keyed by column name;
        on a `List<ModelFile<kind>>` port with one model column, the list of references. `files`: a
        `List<ModelFile<kind>>` input editors keep equal to the model column (the engine resolves model
        files only on model-typed ports). `tags_from`: a prompt input whose `<lora:name:w>` tags editors
        add as rows."""
        hint: dict[str, Any] = {"columns": list(columns)}
        if files:
            hint["files"] = files
        if tags_from:
            hint["tags_from"] = tags_from
        return {"repeat_rows": hint}

    @staticmethod
    def row_model(name: str, kind: str, label: str | None = None) -> dict[str, Any]:
        return {"name": name, "label": label, "cell": {"model": {"kind": kind}}}

    @staticmethod
    def row_toggle(name: str, default: bool = True, label: str | None = None) -> dict[str, Any]:
        return {"name": name, "label": label, "cell": {"toggle": {"default": default}}}

    @staticmethod
    def row_number(name: str, *, min: float, max: float, step: float, default: float, label: str | None = None) -> dict[str, Any]:
        return {"name": name, "label": label, "cell": {"number": {"min": min, "max": max, "step": step, "default": default}}}


class views:
    """The closed set of node views (`NodeSpec.view`)."""

    MEDIA = ("image", "video", "audio")

    @staticmethod
    def compare(a: str, b: str, media: str = "image", mode_input: str | None = None) -> dict[str, Any]:
        """Output ports `a` and `b` shown against each other (wipe, side by side, difference, onion);
        `mode_input` names the input that holds the initial mode."""
        if media not in views.MEDIA:
            raise ValueError(f"compare media must be image, video or audio, got {media!r}")
        view: dict[str, Any] = {"a": a, "b": b, "media": media}
        if mode_input:
            view["mode_input"] = mode_input
        return {"compare": view}

    @staticmethod
    def audio_range(source: str, start: str, end: str) -> dict[str, Any]:
        """The sound of output `source` with a region kept in the `Float` seconds inputs `start` and
        `end`: dragging on the waveform writes both in one edit."""
        return {"audio_range": {"source": source, "start": start, "end": end}}

    @staticmethod
    def stems(sources: list[str]) -> dict[str, Any]:
        """The audio outputs `sources` as stacked lanes on one clock with solo, mute and gain."""
        return {"stems": {"sources": list(sources)}}


class refs:
    """How a node takes reference files (`NodeSpec.references`), so that a name of an asset in its prompt ("@mira") brings its
    files along. PROVISIONAL: the next 0.1.x may change it. `words` say what the prompt calls a file of each kind ("picture",
    "video", "sound"): `"<Picture {n}>"`, or `{nth}` for first, second; a kind without words is described instead. `most` is the
    most files of a kind, `all` of all together. `subject` (`"<Subject {n}>"`) names an asset with several files, after a
    sentence that says which they are."""

    @staticmethod
    def _of(shape: str, **fields: Any) -> dict[str, Any]:
        return {"shape": shape, **_drop_empty(fields)}

    @staticmethod
    def slots(*, picture: list[str] = (), video: list[str] = (), sound: list[str] = (), words: dict[str, str] | None = None,  # type: ignore[assignment]
              most: dict[str, int] | None = None, all: int | None = None, subject: str | None = None, pairs: bool = False,
              sound_needs_picture: bool = False, more: str | None = None, batch: bool = False, latent: str | None = None,
              size: dict[str, Any] | None = None) -> dict[str, Any]:
        """Free sockets of the node, in the order it numbers them (a list input takes any number). It may be a node that the
        conditioning runs into later. `pairs`: the encoder of the negative prompt gets the same files. `more`: a list input for
        the pictures past the sockets. `batch`: the one picture socket takes all pictures as a batch. `latent`: the picture
        socket takes the picture encoded (VAE encode is added). `size` (`refs.sized`): a node that sizes a picture first."""
        return refs._of("slots", picture=list(picture), video=list(video), sound=list(sound), words=words, most=most, all=all,
                        subject=subject, pairs=pairs, sound_needs_picture=sound_needs_picture, more=more, batch=batch,
                        latent=latent, size=size)

    @staticmethod
    def list_of(node: str, input: str, *, words: dict[str, str] | None = None, most: dict[str, int] | None = None, all: int | None = None,
                subject: str | None = None, sound_needs_picture: bool = False) -> dict[str, Any]:
        """One socket, `input`, that a chain of small nodes ends in: `node`, declared with `refs.link`."""
        return refs._of("list", node=node, input=input, words=words, most=most, all=all, subject=subject,
                        sound_needs_picture=sound_needs_picture)

    @staticmethod
    def link(input: str, *, picture: str | None = None, video: str | None = None, sound: str | None = None, video_sound: str | None = None,
             asset: str | None = None, node: str | None = None, most: dict[str, int] | None = None,
             all: int | None = None) -> dict[str, Any]:
        """The small node of a list: the list comes in at `input`, one file at one of the sockets. `video_sound`: the switch for a
        video's own sound, which counts as a sound before the video. A node with an `Opaque<graft.asset>` socket `asset` instead stands
        for one `node` for each file of a whole asset."""
        one = {k: [v] for k, v in (("picture", picture), ("video", video), ("sound", sound)) if v}
        return refs._of("link", input=input, **one, video_sound=video_sound, asset=asset, node=node, most=most, all=all)

    @staticmethod
    def after(node: str, *, latent: str | None = None, picture: str | None = None, vae: str | None = None, target: str | None = None,
              size: dict[str, Any] | None = None, words: dict[str, str] | None = None, most: dict[str, int] | None = None,
              also: list[str] = (), pairs: bool = False) -> dict[str, Any]:
        """Nodes between this encoder and what reads its conditioning, one `node` for each picture. It takes the picture encoded at
        `latent` (VAE encode is added), or itself at `picture`, with its `vae` and the sampler's latent at `target` when it has those.
        `size` (`refs.sized`): a node that sizes the picture first. `also`: sockets of the encoder that get the pictures too.
        `pairs`: the encoder of the negative prompt gets the same files."""
        return refs._of("after", node=node, latent=latent, picture=[picture] if picture else [], vae=vae, target=target, size=size,
                        words=words, most=most, also=list(also), pairs=pairs)

    @staticmethod
    def sized(node: str, input: str = "image", output: str = "image", set: dict[str, Any] | None = None,
              set_several: dict[str, Any] | None = None, take: list[str] = ()) -> dict[str, Any]:
        """The node that sizes a picture, its settings, those that differ with several references, and the inputs of the node
        that takes the references which it gets as they are (`take`)."""
        return {"node": node, "input": input, "output": output,
                **_drop_empty({"set": set, "set_several": set_several, "take": list(take)})}

    @staticmethod
    def spoken(*, sound: str | None = None, said: str | None = None, said_needed: bool = False) -> dict[str, Any]:
        """The text is spoken: a name is said as a word. With `sound`, a name at the very start of the text chooses the voice:
        the asset's sound goes there, what the clip says into `said` when that is empty (`said_needed`: without it the voice
        cannot be used)."""
        return refs._of("spoken", sound=[sound] if sound else [], said=said, said_needed=said_needed)

    @staticmethod
    def words_only(instead: str | None = None) -> dict[str, Any]:
        """The node reads words only; `instead` names the one that takes files (`<plugin>/<id>`, or an id of this plugin)."""
        return refs._of("none", instead=instead)


def arch(bound: str | None = None, *, from_input: str | None = None, from_model_file: str | None = None,
         from_input_or_model_file: tuple[str, str] | None = None) -> dict[str, Any]:
    """An architecture type parameter, optionally bound from a constant input or a model file.
    `from_input_or_model_file=(input, file)`: the constant input names the arch unless it is `auto`, then the model file's."""
    bind = ({"from_input": from_input} if from_input else {"from_model_file": from_model_file} if from_model_file else
            {"from_input_or_model_file": {"input": from_input_or_model_file[0], "file": from_input_or_model_file[1]}}
            if from_input_or_model_file else None)
    return {"kind": {"arch": {"bound": bound}}, "bind": bind}


def tvar(*one_of: str) -> dict[str, Any]:
    """A whole-type parameter (`T`), optionally bounded: `tvar("Int", "Float", "String")`."""
    return {"kind": {"type": {"one_of": list(one_of)} if one_of else {}}, "bind": None}


def seed(mode: str = "random", value: int = 0) -> dict[str, Any]:
    """The default of a `Seed` input: `random` (a new seed every run), `increment` or `fixed`, with the value to start from."""
    return {"mode": mode, "value": value}


def comfy(class_type: str, inputs: dict[str, str] | None = None, outputs: list[str] | None = None, widgets: list[str] | None = None) -> dict[str, Any]:
    """The ComfyUI node this one stands for when a ComfyUI workflow is imported: its input names to ours, its outputs in order, its
    widget values in order."""
    return {"class_type": class_type, "inputs": inputs or {}, "outputs": outputs or [], "widgets": widgets or []}


@dataclass
class Declaration:
    spec: dict[str, Any]
    fn: Callable[..., dict[str, Any]] = field(repr=False)


def node(
    *,
    id: str,
    version: str = "1.0",
    title: str,
    category: str,
    description: str = "",
    inputs: list[In] = (),  # type: ignore[assignment]
    outputs: list[Out] = (),  # type: ignore[assignment]
    type_params: dict[str, dict[str, Any]] | None = None,
    device: str = "any",
    models: list[str] | None = None,
    vram_hint_mb: int | None = None,
    chain: bool = False,
    cache: str = "memory",
    output_node: bool = False,
    writes: str | None = None,
    effect: dict[str, Any] | None = None,
    deprecated: str | None = None,
    migrations: list[dict[str, Any]] | None = None,
    comfy: dict[str, Any] | None = None,
    view: dict[str, Any] | None = None,
    category_labels: dict[str, str] | None = None,
    keywords: list[str] | None = None,
    was: list[str] | None = None,
    require_any: list[list[str]] | None = None,
    references: dict[str, Any] | None = None,
    text_through: dict[str, str] | None = None,
    names_in: list[str] | None = None,
) -> Callable[[Callable[..., dict[str, Any]]], Callable[..., dict[str, Any]]]:
    """Declare a Python node. The entry is `<module>:<function name>`. `view` comes from `views`
    (`views.compare(...)`); `category_labels` gives display labels for this node's category path or its
    segments (the plugin-wide table in `[tool.graft].category_labels` is merged in by the manifest builder);
    `keywords` are extra search words (synonyms and the names other tools use, e.g. "KSampler"). `was` lists the ids
    this node had before: a rename of a node, port or choice needs `was` (`choices_were`) and a minor version.
    `writes="session"` says that an output node writes only the session's temporary files (`ctx.temp_path`), or none: a run that
    holds files, as a test run of an agent does, still performs it. Without it an output node counts as one that saves.
    `require_any` lists groups of optional inputs of which at least one must be set (`[["bank", "bank_file"]]`).

    PROVISIONAL, for names of assets in prompts: `references` (`refs`) says how the node takes reference files; `text_through` maps a text
    input that is handed on unchanged to its output; `names_in` lists the text inputs in which "@name" means an asset (absent: every
    String input with the prompt field)."""

    def wrap(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
        spec = {
            "id": id,
            "version": version,
            "title": title,
            "category": category,
            "description": description or (fn.__doc__ or "").strip(),
            "inputs": [p.spec() for p in inputs],
            "outputs": [p.spec() for p in outputs],
            "type_params": [{"name": n, **tp} for n, tp in (type_params or {}).items()],
            "implementations": [{"worker": "python", "entry": f"{fn.__module__}:{fn.__name__}", "priority": 0}],
            "resources": _drop_empty({"device": device, "models": models or [], "vram_hint_mb": vram_hint_mb, "chain": chain}),
            "cache": cache,
            "pure": False,
            "effect": effect,
            "output_node": output_node,
            "deprecated": deprecated,
            "migrations": migrations or [],
            "comfy": comfy,
        }
        if writes:
            spec["writes"] = writes
        if view:
            spec["view"] = view
        if keywords:
            spec["keywords"] = sorted({k.strip() for k in keywords if k.strip()}, key=lambda k: (k.lower(), k))
        if category_labels:
            spec["category_labels"] = dict(sorted(category_labels.items()))
        if was:
            spec["aliases"] = list(was)
        if require_any:
            spec["require_any"] = [list(group) for group in require_any]
        if references:
            spec["references"] = references
        if text_through:
            spec["text_through"] = dict(sorted(text_through.items()))
        if names_in is not None:
            spec["names_in"] = list(names_in)
        _REGISTRY.append({"spec": spec, "fn": fn})
        fn.__graft_spec__ = spec  # type: ignore[attr-defined]
        return fn

    return wrap


def declarations() -> list[Declaration]:
    return [Declaration(spec=d["spec"], fn=d["fn"]) for d in _REGISTRY]



# Plugin-level declarations a module makes at import, next to its nodes (python-sdk.md, "Declarations in code"): the
# manifest builder merges them with the [tool.graft] tables of pyproject.toml, for the plugin whose modules made them.
_PLUGIN_DECLS: dict[str, list[tuple[str, Any]]] = {"archs": [], "model_rules": [], "models": [], "cards": [], "category_labels": []}


def _caller_module(depth: int = 2) -> str:
    import sys

    return str(sys._getframe(depth).f_globals.get("__name__", ""))


def _record(table: str, value: Any) -> Any:
    _PLUGIN_DECLS[table].append((_caller_module(3), value))
    return value


def arch_spec(id: str, title: str, *, parent: str | None = None, latent: dict[str, Any] | None = None,
              text_encoder: str | None = None, vae: bool = False, sampling: dict[str, Any] | None = None) -> dict[str, Any]:
    """Declare an architecture id (as `[tool.graft] archs`). `latent` is the LatentSpec: `channels`, `downscale`,
    `size_step` (the sides are a multiple of it, when that is more than `downscale`), `max_pixels` (the largest size it is made for) and,
    for video and audio latents, `kind` (image | video | audio | av), `temporal`, `frames_rule`, `audio_rate`,
    `sample_rate`, `parts` ({name: LatentSpec}).

    `sampling` (PROVISIONAL in 0.1.1): what a Sampler fed by a model of it is set to when the model is wired in, `steps`,
    `cfg`, `sampler` and `scheduler`, and `variants` of one file of the family, tried in order: each has a `name` (the
    choice of the loader's `variant` input that means it), `words` (an entry matches when each of its space-separated words
    is in the file name, read in lower case with `-` as `_` and without its extension), an optional `pattern` (a regular
    expression searched in that name) and its own four values. An architecture without one has its parent's."""
    spec: dict[str, Any] = {"id": id, "title": title}
    if parent:
        spec["parent"] = parent
    if latent:
        spec["latent"] = dict(latent)
    if text_encoder:
        spec["text_encoder"] = text_encoder
    if vae:
        spec["vae"] = True
    if sampling:
        spec["sampling"] = dict(sampling)
    return _record("archs", spec)


def model_rule(kind: str, *, tensors: list[dict[str, Any]] | None = None, arch: str | None = None, subtype: str | None = None,
               capabilities: list[str] | None = None, prefixes: list[str] | None = None, description: str = "", folder: bool = False,
               config: dict[str, Any] | None = None, files: list[str] | None = None) -> dict[str, Any]:
    """Declare a header rule (as `[[tool.graft.model_rules]]`); a shape entry of None or -1 is any size."""
    rule: dict[str, Any] = {"kind": kind}
    for key, value in (("arch", arch), ("subtype", subtype), ("capabilities", capabilities), ("prefixes", prefixes),
                       ("tensors", tensors), ("description", description), ("folder", folder), ("config", config), ("files", files)):
        if not _is_empty(value):
            rule[key] = value
    if rule.get("tensors"):
        rule["tensors"] = [{**t, **({"shape": [-1 if d is None else d for d in t["shape"]]} if "shape" in t else {})} for t in rule["tensors"]]
    return _record("model_rules", rule)


def declare_model(**keys: Any) -> dict[str, Any]:
    """Declare a model Graft downloads for the user (the keys of `[[tool.graft.models]]`, `graft.model_decl`)."""
    return _record("models", dict(keys))


def declare_card(**keys: Any) -> dict[str, Any]:
    """Declare a card of the model library (the keys of `[[tool.graft.cards]]`, `graft.card_decl`)."""
    return _record("cards", dict(keys))


def category_label(path: str, label: str) -> None:
    """A display label for a category path or segment (as `[tool.graft.category_labels]`)."""
    _record("category_labels", (path, label))


def plugin_declarations(prefixes: tuple[str, ...]) -> dict[str, list[Any]]:
    """The declarations made by modules under `prefixes` (top-level package names), in declaration order."""

    def mine(module: str) -> bool:
        return module.split(".")[0] in prefixes

    return {table: [value for module, value in items if mine(module)] for table, items in _PLUGIN_DECLS.items()}
