"""Adapter file keys: which module each tensor belongs to, in which naming scheme, and what kind of adapter.

LoRA files name their target modules in several schemes. Every key is split into a namespace (`model`,
`te1`, `te2`), a module path in that scheme and a normalised suffix:

| Scheme | Example key | Path form |
|---|---|---|
| kohya / LyCORIS | `lora_unet_input_blocks_4_1_proj_in.lora_down.weight`, `lora_te1_text_model_..._q_proj.hada_w1_a` | underscored |
| diffusers / PEFT, ai-toolkit | `transformer.transformer_blocks.0.attn.to_q.lora_A.weight`, `unet.down_blocks...lora_B.weight` | dotted |
| reference names with PEFT suffixes | `diffusion_model.double_blocks.0.img_attn.qkv.lora_A.weight` | dotted |
| PEFT state dicts | `base_model.model.layers.0.attention.to_q.lora_A.default.weight` | dotted, wrapper and adapter name dropped |
| XLabs (FLUX) | `double_blocks.0.processor.qkv_lora1.down.weight` | dotted, translated by `targets` |
| ai-toolkit | `diffusion_model.layers.0.attention.to_q.lora_A.weight`, `base_model.model.blocks.0...` | dotted |
| musubi-tuner, kohya sd-scripts on DiTs | `lora_unet_blocks_0_attn_qkv_proj.lora_down.weight` | underscored |
| DiffSynth-Studio | `blocks.0.attn.qkv_proj.lora_A.default.weight` (no prefix) | dotted; style `diffsynth` |
| TaoMate-RefVSR (MiniMax H3 names, bare lowercase factors) | `blocks.0.attn.qkv_proj.lora_a` (no prefix) | dotted |
| LyCORIS native names | `lycoris_blocks_0_attn_to_q.oft_blocks` | underscored |
| dot-separated trainers | `diffusion_model.layers.0.attention.to_q.lora.down.weight` | dotted |

A PEFT `base_model.model.` wrapper is dropped first; what follows is read as above, a bare module path being the
model's; so is a dotted key with an adapter suffix and no known prefix (DiffSynth, reference trainers). Suffixes become one vocabulary: `lora_A`/`down` (also PEFT's `lora_A.<adapter>.weight` with the adapter
name `default`, and bare `lora_A` / `lora_B` without `.weight`, also lowercase) -> `lora_down.weight`, `lora_B`/`up` -> `lora_up.weight`,
PEFT's `lora_magnitude_vector` -> `dora_scale`; LyCORIS names (`hada_*`, `lokr_*`, `lora_mid`, `diff`,
`diff_b`, `alpha`, `dora_scale`, `oft_blocks`, `rescale`, GLoRA's `a1`/`a2`/`b1`/`b2`) stay as they are. `<module>.diff_m`
(the lightx2v distillation files' offset of a block's `modulation` parameter) is read as `<module>.modulation.diff`.

`file_style` names the one producer whose fused rows differ from everyone else's: DiffSynth-Studio writes PEFT's
`.default.` infix without PEFT's wrapper and keeps a checkpoint's per-head interleaved fused QKV rows (MiniMax-H3), so
an index may resolve its fused names differently (`targets.ComponentIndex.styles`).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

# Underscored (kohya) prefixes -> namespace.
_KOHYA = {"lora_unet_": "model", "lora_transformer_": "model", "lycoris_": "model", "lora_te1_": "te1", "lora_te2_": "te2",
          "lora_te_": "te1"}
# Dotted prefixes -> namespace; the prefix is dropped from the path.
_DOTTED = {"transformer.": "model", "unet.": "model", "model.diffusion_model.": "model", "diffusion_model.": "model",
           "text_encoder.": "te1", "text_encoder_2.": "te2"}
# Reference-name roots that may appear without a prefix (FLUX double / single blocks, XLabs).
_BARE_MODEL = ("double_blocks.", "single_blocks.", "transformer_blocks.", "single_transformer_blocks.")
PEFT_WRAPPER = "base_model.model."

# Normalised suffix vocabulary. Longer forms first so that `lora_down.weight` wins over `down.weight`.
_SUFFIXES = {
    "lora_down.weight": "lora_down.weight", "lora_up.weight": "lora_up.weight", "lora_mid.weight": "lora_mid.weight",
    "lora_A.weight": "lora_down.weight", "lora_B.weight": "lora_up.weight",
    "lora_A.default.weight": "lora_down.weight", "lora_B.default.weight": "lora_up.weight",
    "lora_A": "lora_down.weight", "lora_B": "lora_up.weight",  # bare PEFT factors without ".weight" (the MOSS edit LoRA)
    "lora_a": "lora_down.weight", "lora_b": "lora_up.weight",  # bare lowercase factors (TaoMate-RefVSR)
    "lora_magnitude_vector.weight": "dora_scale", "lora_magnitude_vector": "dora_scale",
    "lora.down.weight": "lora_down.weight", "lora.up.weight": "lora_up.weight",
    "down.weight": "lora_down.weight", "up.weight": "lora_up.weight",
    "hada_w1_a": "hada_w1_a", "hada_w1_b": "hada_w1_b", "hada_w2_a": "hada_w2_a", "hada_w2_b": "hada_w2_b",
    "hada_t1": "hada_t1", "hada_t2": "hada_t2",
    "lokr_w1": "lokr_w1", "lokr_w1_a": "lokr_w1_a", "lokr_w1_b": "lokr_w1_b",
    "lokr_w2": "lokr_w2", "lokr_w2_a": "lokr_w2_a", "lokr_w2_b": "lokr_w2_b", "lokr_t2": "lokr_t2",
    "diff": "diff", "diff_b": "diff_b", "diff_m": "diff", "alpha": "alpha", "dora_scale": "dora_scale",
    "oft_blocks": "oft_blocks", "rescale": "rescale",
    "a1.weight": "a1.weight", "a2.weight": "a2.weight", "b1.weight": "b1.weight", "b2.weight": "b2.weight",
}
_DOTTED_SUFFIX = re.compile(r"\.(" + "|".join(re.escape(s) for s in sorted(_SUFFIXES, key=len, reverse=True)) + r")$")


@dataclass(frozen=True)
class Located:
    namespace: str  # "model" | "te1" | "te2"
    path: str  # module path in the file's scheme (underscored for kohya names)
    underscored: bool
    suffix: str  # normalised suffix


@dataclass
class Group:
    """Every tensor of one adapter: normalised suffix -> file key."""

    namespace: str
    path: str
    underscored: bool
    keys: dict[str, str] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.namespace}:{self.path}"


def locate(key: str) -> Located | None:
    """Namespace, module path and normalised suffix of one file key, or None for a key of no known scheme."""
    for prefix, ns in _KOHYA.items():
        if key.startswith(prefix):
            name, dot, suffix = key[len(prefix):].partition(".")
            if dot and suffix in _SUFFIXES:
                return Located(ns, name + ("_modulation" if suffix == "diff_m" else ""), True, _SUFFIXES[suffix])
            return None
    m = _DOTTED_SUFFIX.search(key)
    if m is None:
        return None
    module, suffix = key[: m.start()], _SUFFIXES[m.group(1)]
    if m.group(1) == "diff_m":
        module += ".modulation"
    peft = module.startswith(PEFT_WRAPPER)
    if peft:
        module = module[len(PEFT_WRAPPER):]
    for prefix, ns in _DOTTED.items():
        if module.startswith(prefix):
            return Located(ns, module[len(prefix):], False, suffix)
    if peft or module.startswith(_BARE_MODEL) or (module and not module.startswith(("lora_", "text_model."))):
        return Located("model", module, False, suffix)
    return None


def group_keys(keys: Iterable[str]) -> tuple[dict[str, Group], list[str]]:
    """Adapter groups by `namespace:path`, and the keys of no known scheme (strays, reported)."""
    groups: dict[str, Group] = {}
    strays: list[str] = []
    for key in keys:
        loc = locate(key)
        if loc is None:
            strays.append(key)
            continue
        g = groups.setdefault(f"{loc.namespace}:{loc.path}", Group(loc.namespace, loc.path, loc.underscored))
        if loc.suffix in g.keys:
            strays.append(key)  # two spellings of one tensor: never guess which one wins
            continue
        g.keys[loc.suffix] = key
    return groups, strays


_KINDS = (
    ("oft_blocks", "oft", {"oft_blocks"}, {"rescale"}),
    ("a1.weight", "glora", {"a1.weight", "a2.weight", "b1.weight", "b2.weight"}, set()),
    ("hada_w1_a", "loha", {"hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"}, {"hada_t1", "hada_t2"}),
    ("lokr_", "lokr", set(), {"lokr_w1", "lokr_w1_a", "lokr_w1_b", "lokr_w2", "lokr_w2_a", "lokr_w2_b", "lokr_t2"}),
    ("lora_mid.weight", "locon_tucker", {"lora_down.weight", "lora_up.weight", "lora_mid.weight"}, set()),
    ("lora_down.weight", "lora", {"lora_down.weight", "lora_up.weight"}, {"diff_b"}),  # diff_b: a bias delta beside the factors
    ("diff", "diff", {"diff"}, {"diff_b"}),
)
_COMMON = {"alpha", "dora_scale"}


def classify(suffixes: Mapping[str, str] | Iterable[str]) -> str:
    """The adapter kind of a group, or a description of why it is not a supported adapter.

    Kinds: lora (incl. LoCon), locon_tucker, loha, lokr, diff, bias (`diff_b` alone), oft (BOFT when its blocks are
    4-D, decided by `mapping`), glora. `dora_scale` may accompany the additive ones.
    A group with a tensor outside its kind's vocabulary is never merged as that kind.
    """
    present = set(suffixes)
    if present - {"alpha"} == {"diff_b"}:
        return "bias"
    for marker, kind, required, optional in _KINDS:
        if not any(s.startswith(marker) for s in present):
            continue
        missing = required - present
        if missing:
            return f"incomplete {kind} (missing {', '.join(sorted(missing))})"
        extra = present - required - optional - _COMMON
        if extra:
            return f"{kind} with extra {', '.join(sorted(extra))}"
        if kind == "lokr" and not _lokr_complete(present):
            return "incomplete lokr"
        return kind
    return "unknown (" + ", ".join(sorted(present)) + ")"


def file_style(keys: Iterable[str]) -> str:
    """`diffsynth` for DiffSynth-Studio files (PEFT's `.default.` infix without its `base_model.model.` wrapper), else
    `default`."""
    keys = list(keys)
    if any(".default." in k for k in keys) and not any(k.startswith(PEFT_WRAPPER) for k in keys):
        return "diffsynth"
    return "default"


def _lokr_complete(present: set[str]) -> bool:
    w1 = "lokr_w1" in present or {"lokr_w1_a", "lokr_w1_b"} <= present
    w2 = "lokr_w2" in present or {"lokr_w2_a", "lokr_w2_b"} <= present
    return w1 and w2


def file_format(groups: Mapping[str, Group], metadata: Mapping[str, object]) -> str:
    """A label for reports: kohya / LyCORIS, diffusers / PEFT, XLabs, reference names."""
    sample = next(iter(groups.values()), None)
    if sample is None:
        return "empty"
    if sample.underscored:
        module = str(metadata.get("ss_network_module", "")) or "kohya"
        return f"kohya ({module})"
    if any(".processor." in g.path for g in groups.values()):
        return "xlabs"
    keys = [k for g in groups.values() for k in g.keys.values()]
    if any(k.startswith(PEFT_WRAPPER) for k in keys):
        return "peft"
    if file_style(keys) == "diffsynth":
        return "diffsynth"
    if any(k.startswith(("transformer.", "unet.", "text_encoder")) for k in keys):
        return "diffusers / peft"
    return "reference names (peft suffixes)"
