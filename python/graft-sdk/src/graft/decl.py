"""Node declarations. The decorator only records a declaration; importing a plugin has no other
side effects. The JSON produced here is exactly the Rust `NodeSpec` (protocol/plugin-manifest.schema.json).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

SAMPLERS = [
    "euler",
    "euler_ancestral",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_sde",
    "dpmpp_3m_sde",
    "ddim",
    "uni_pc",
]
SCHEDULERS = ["normal", "karras", "exponential", "sgm_uniform", "simple", "beta"]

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
    optional: bool = False
    label: str | None = None
    description: str | None = None
    min: float | None = None
    max: float | None = None
    step: float | None = None
    choices: list[str] | None = None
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

    def spec(self) -> dict[str, Any]:
        constraints = _drop_empty(
            {
                "min": self.min,
                "max": self.max,
                "step": self.step,
                "choices": self.choices or [],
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
    name: str
    ty: str
    label: str | None = None
    caps_from: str | None = None

    def spec(self) -> dict[str, Any]:
        return _drop_empty({"name": self.name, "ty": self.ty, "label": self.label, "caps_from": self.caps_from})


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
    def file(*extensions: str) -> dict[str, Any]:
        return {"file": {"extensions": list(extensions)}}

    @staticmethod
    def model(kind: str, arch: str | None = None) -> dict[str, Any]:
        return {"model": {"kind": kind, "arch": arch}}

    @staticmethod
    def video() -> dict[str, Any]:
        """`File<video/*>`: pick / drop, poster and an inline player."""
        return {"video": {}}

    @staticmethod
    def audio() -> dict[str, Any]:
        """`File<audio/*>`: pick / drop, waveform and playback."""
        return {"audio": {}}

    @staticmethod
    def text_file(*extensions: str) -> dict[str, Any]:
        """`File<text/*>`: pick / drop and a monospace preview of the first lines."""
        return {"text_file": {"extensions": list(extensions)}}


class views:
    """The closed set of node views (`NodeSpec.view`)."""

    MEDIA = ("image", "video")

    @staticmethod
    def compare(a: str, b: str, media: str = "image", mode_input: str | None = None) -> dict[str, Any]:
        """Output ports `a` and `b` shown against each other (wipe, side by side, difference, onion);
        `mode_input` names the input that holds the initial mode."""
        if media not in views.MEDIA:
            raise ValueError(f"compare media must be image or video, got {media!r}")
        view: dict[str, Any] = {"a": a, "b": b, "media": media}
        if mode_input:
            view["mode_input"] = mode_input
        return {"compare": view}


def arch(bound: str | None = None, *, from_input: str | None = None, from_model_file: str | None = None) -> dict[str, Any]:
    """An architecture type parameter, optionally bound from a constant input or a model file."""
    bind = {"from_input": from_input} if from_input else {"from_model_file": from_model_file} if from_model_file else None
    return {"kind": {"arch": {"bound": bound}}, "bind": bind}


def tvar(*one_of: str) -> dict[str, Any]:
    """A whole-type parameter (`T`), optionally bounded: `tvar("Int", "Float", "String")`."""
    return {"kind": {"type": {"one_of": list(one_of)} if one_of else {}}, "bind": None}


def seed(mode: str = "random", value: int = 0) -> dict[str, Any]:
    return {"mode": mode, "value": value}


def comfy(class_type: str, inputs: dict[str, str] | None = None, outputs: list[str] | None = None, widgets: list[str] | None = None) -> dict[str, Any]:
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
    effect: dict[str, Any] | None = None,
    deprecated: str | None = None,
    migrations: list[dict[str, Any]] | None = None,
    comfy: dict[str, Any] | None = None,
    view: dict[str, Any] | None = None,
    category_labels: dict[str, str] | None = None,
    keywords: list[str] | None = None,
) -> Callable[[Callable[..., dict[str, Any]]], Callable[..., dict[str, Any]]]:
    """Declare a Python node. The entry is `<module>:<function name>`. `view` comes from `views`
    (`views.compare(...)`); `category_labels` gives display labels for this node's category path or its
    segments (the plugin-wide table in `[tool.graft].category_labels` is merged in by the manifest builder);
    `keywords` are extra search words (synonyms and the names other tools use, e.g. "KSampler")."""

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
        if view:
            spec["view"] = view
        if keywords:
            spec["keywords"] = sorted({k.strip() for k in keywords if k.strip()}, key=lambda k: (k.lower(), k))
        if category_labels:
            spec["category_labels"] = dict(sorted(category_labels.items()))
        _REGISTRY.append({"spec": spec, "fn": fn})
        fn.__graft_spec__ = spec  # type: ignore[attr-defined]
        return fn

    return wrap


def declarations() -> list[Declaration]:
    return [Declaration(spec=d["spec"], fn=d["fn"]) for d in _REGISTRY]

