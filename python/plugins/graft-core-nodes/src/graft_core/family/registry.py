"""The family registry: what the shared nodes (latent, sampling, LoRA, VAE) look up for an architecture instead of
hard-coding SDXL and FLUX.1 (docs/contracts/families.md).

A family registers one `FamilySpec` at import (`register_family`); `family_for(arch)` walks the dotted ancestors of an
arch id (`flux1.dev` -> `flux1`). Built-in families live in `graft_core.sdxl.family`, `graft_core.flux.family` and
one folder each under `graft_core.families`; a pack registers from its own modules. The first lookup imports the
built-in ones, so a node module never needs to import a family by name.
"""

from __future__ import annotations

import importlib
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol

from graft_core import owners

BUILTIN = ("graft_core.sdxl.family", "graft_core.flux.family", "graft_core.families")


@dataclass(frozen=True, kw_only=True)
class LatentLayout:
    """The shape of a family's latent: channels, how much smaller than the picture or the clip it is, the sizes it takes."""

    kind: Literal["image", "video", "audio", "av"]
    channels: int
    spatial: int = 8  # pixel downscale per latent cell
    temporal: int = 1  # video: frames per latent frame (the exact rule is frames_rule)
    frames_rule: str | None = None  # "4n+1" (Wan, Hunyuan), "8n+1" (LTX), "17n+5->5n+2" (H3); None for images
    pixel_multiple: int = 8  # image sides the family takes: 16 for 2x2-packed DiTs, 32 for some video DiTs
    fps: float | None = None  # video: the rate the family's clips play at (an empty latent and the decoder take it)
    audio_rate: float | None = None  # audio latent frames per second
    sample_rate: int | None = None  # audio sample rate the VAE decodes to
    parts: dict[str, LatentLayout] | None = None  # kind "av": {"video": ..., "audio": ...}


@dataclass(frozen=True, kw_only=True)
class SamplingDefaults:
    """What a model of the family samples with when its descriptor has no `sampling` block of its own."""

    kind: Literal["discrete", "flow"]
    prediction: str = "eps"  # eps | v | flow
    ztsnr: bool = False
    shift: dict = field(default_factory=lambda: {"mode": "none"})
    # none | fixed{mu} | dynamic{base_shift,max_shift,base_seq,max_seq,terminal} | empirical{fn} | sigmas{list} | logit_normal{mu,std}
    guidance_embed: bool = False
    steps: int = 28
    cfg: float = 1.0
    sampler: str = "euler"
    scheduler: str = "simple"
    # How CFG mixes the two sides (sampling/guidance.py): standard u + s(c - u); from_cond the same, written from the conditional
    # side, c + (s - 1)(c - u), as Z-Image and Krea 2 are released (it rounds differently); true_cfg the standard one, rescaled per
    # token to the conditional prediction's norm (Qwen-Image); none: one pass (distilled). At s = 1 each runs one pass.
    cfg_mode: str = "standard"
    distilled: bool = False  # made for one pass a step: CFG and a negative prompt act, with a warning that says what they cost
    per_part: dict[str, SamplingDefaults] | None = None  # joint AV: one per latent part
    # Expert switch by model time t (flow: sigma) for two-expert (MoE) models, high noise first: each expert runs while
    # t >= its until_t (Wan 2.2 T2V: [{"role": "high", "from_t": 1.0, "until_t": 0.875, "cfg": 4.0}, {"role": "low", ...}]);
    # "cfg" is the template default, the Sampler's cfg / cfg_2 decide.
    experts: list[dict] | None = None
    output_heads: list[float] | None = None  # per-step output heads: descending sigmas, head i runs for sigma in (h[i+1], h[i]]
    cfg_normalization: float = 0.0  # > 0: the guided prediction's norm is capped at this times the conditional one's (Z-Image)
    cfg_truncation: float = 1.0  # < 1: CFG stops (one pass) once 1 - t exceeds this (Z-Image)
    uncond_skip_layers: tuple[int, ...] = ()  # layers the unconditional pass skips (extra["skip_layers"], MOSS: (22,))


@dataclass(frozen=True, kw_only=True)
class TextSlot:
    """One text encoder a family's models take: its name in the loaded module, what runs it, the file that fits."""

    name: str  # "te1" | "te2" | "qwen" | "t5" ... (LoRA namespace and tower attribute)
    runtime: str  # "clip" | "t5" | "decoder_llm" | "t5gemma" | "byt5"
    subtype: str  # registry subtype the picker filters on: "clip_l", "qwen3_4b", "umt5_xxl", ...
    options: dict = field(default_factory=dict)  # recipe id, max tokens, vision on/off


class NetworkAdapter(Protocol):
    """One network call on a batch of conditioning entries (sampling/models.py): `x_in` already scaled by c_in and
    repeated once per entry, model time `t` (a scalar, or per token `[B, N]`), the entries and the merged extension
    keyword arguments; returns the raw prediction in float32 (a dict of per-part predictions for "av" latents). The sampler calls it
    with these four arguments and no others.

    Optional attributes tell the sampler what the network can do. Without one it does the safe thing:
    - `batch_tokens`: "pad" or "repeat", how entries with texts of different lengths share a call (None: a call each);
    - `token_patch`: `(t, h, w)` latent cells of one token, `(1, 2, 2)` if not given;
    - `per_token_time`: True when `t` can be one time per token (kept parts of a clip are then given as clean);
    - `regional_attention`: "cross", "text_first" or "image_first", where picture and text tokens are in an attention call, so that
      prompts with an area share one picture (None: their predictions are blended);
    - `reads`: the inputs of other nodes that the network reads, by name: keyword arguments of extensions and guiders (`extra`) and extras that
      nodes put on the prompts (`sampling.settings.with_inputs`). `()` reads none. An input it does not name gives a warning on the Sampler with
      the title of the node it came from (None: nothing is said). `output_head` and `skip_layers` from the family's own sampling defaults and
      what the text encoder wrote do not belong in it."""

    def __call__(self, x_in: Any, t: Any, entries: list[Any], extra: dict | None = None) -> Any: ...


@dataclass(frozen=True, kw_only=True)
class FamilySpec:
    """Everything the shared nodes need to know about a model family. Only the first five have no default."""

    arch: str  # root id; dotted variants below it ("wan22.a14b")
    title: str
    latent: LatentLayout | Callable[[str], LatentLayout]  # one layout, or one per variant arch
    sampling: Callable[[str], SamplingDefaults]  # arch -> defaults
    adapter: Callable[[Any, Any, dict], NetworkAdapter]  # (network module, device, descriptor) -> adapter
    variants: dict[str, str] = field(default_factory=dict)  # child id -> title
    rules: list[dict] = field(default_factory=list)  # ModelRuleSpec dicts, declared through g.model_rule by the family
    inspect: Callable[[Path], Any] | None = None  # header-only variant / storage / config from shapes
    load_network: Callable[[dict], Any] | None = None  # descriptor -> CPU or meta module (the @g.model_loader target)
    text: tuple[TextSlot, ...] = ()
    vae: str | None = None  # VAE component id in graft_core.components.vae.registry ("kl")
    vaes: tuple[str, ...] = ()  # more VAE ids the family takes, each in its own latent layout (the audio VAE of video with sound)
    lora: Callable[[str, Path | None], dict[str, Any]] | None = None  # (arch, base file) -> {"model": index}; base None -> text towers
    lora_component: str = "unet"  # the live module name LoRA targets and patch sync use for the network
    preview: str | None = None  # path of the family's preview_matrices.json
    patch_points: tuple[str, ...] = ()  # model-patch hook points the network calls (graft_core.patches)
    tiny: Callable[[Path, int], None] | None = None  # writes tiny random weights (dev harness)
    # Activation bytes of one network call on `rows` batched conditioning entries for a latent of `shape`
    # ((shape, rows, descriptor) -> bytes; in a sampler the descriptor's `call` holds what the shape does not say, see
    # `sampling.run.with_call`); the sampler halves its CFG batch until 1.5x this fits free VRAM. None: up to
    # 4 entries per call, as before.
    activation: Callable[[tuple[int, ...], int, dict], int] | None = None
    references: bool | None = None  # the network reads what Reference latent adds; None: not said (the node warns)
    reference_nodes: str = ""  # the family's own nodes for reference pictures: Reference latent then refuses and names them
    # Extras with one row per text token (`[L]`, `[1, L]` or `[1, L, D]`), which Concat conditioning joins as it joins the tokens, and
    # the value of a token whose conditioning has no such extra (None: it adds no rows).
    token_extras: dict[str, Any] = field(default_factory=dict)

    def layout(self, arch: str | None = None) -> LatentLayout:
        return self.latent(arch or self.arch) if callable(self.latent) else self.latent


_lock = threading.RLock()
_specs: dict[str, FamilySpec] = {}
_loaded = False


def register_family(spec: FamilySpec) -> None:
    """Register a family at import. Registering the same root twice is an error unless it is the same spec."""
    with _lock:
        known = _specs.get(spec.arch)
        owners.claim("model family", spec.arch, same=known == spec)
        if known is not None and known != spec:
            raise ValueError(f"family {spec.arch!r} is registered twice")
        _specs[spec.arch] = spec


def _ensure() -> None:
    global _loaded
    if _loaded:
        return
    with _lock:
        if _loaded:
            return
        _loaded = True
        for module in BUILTIN:
            importlib.import_module(module)


def find_family(arch: str | None) -> FamilySpec | None:
    """The family of `arch` or of its nearest dotted ancestor, or None."""
    if not arch:
        return None
    _ensure()
    parts = arch.split(".")
    for n in range(len(parts), 0, -1):
        spec = _specs.get(".".join(parts[:n]))
        if spec is not None:
            return spec
    return None


def family_for(arch: str) -> FamilySpec:
    """Like `find_family`, but an arch no family registered is a LookupError."""
    spec = find_family(arch)
    if spec is None:
        raise LookupError(f"no model family is registered for the {arch!r} architecture")
    return spec


def families() -> list[FamilySpec]:
    """Every registered family, in registration order (built-in ones first)."""
    _ensure()
    with _lock:
        return list(_specs.values())
