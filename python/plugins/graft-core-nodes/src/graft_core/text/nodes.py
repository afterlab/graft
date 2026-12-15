"""LoadTextEncoder: the generic loader of decoder-LLM text encoders (Qwen3, Qwen3-VL, Qwen2.5-VL, Qwen3.5) for the
families whose text slot runs on the decoder runtime (`TextSlot.runtime == "decoder_llm"`), plus the registry header
rules that give these files their subtypes (the picker filters on them).

The output `Clip<A>` is bound to the chosen family; its descriptor names the slot (the tower attribute of the loaded
module), the encoder family, the layers built (a family's recipe taps decide how deep the decoder runs) and the
device policy. Family encode nodes call `graft_core.text.api.encode_with(ctx, clip, recipe, prompts)`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g
from graft import In, Out
from torch import nn

from graft_core.family.descriptor import component, file_identity, handle
from graft_core.family.registry import TextSlot, families, find_family
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.text.registry import (
    FAMILIES,
    NotAnEncoder,
    EncoderInfo,
    family_of_subtype,
    get_recipe,
    inspect,
    needed_layers,
)

LOADER = "graft_core.text_encoder"
STORAGE = ["auto", "bf16", "fp8_e4m3fn"]
DEVICES = ["auto", "gpu", "stream", "cpu"]
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1, "uint8": 1}


def decoder_slots(arch: str) -> list[TextSlot]:
    spec = find_family(arch)
    return [] if spec is None else [s for s in spec.text if s.runtime == "decoder_llm"]


# Families whose text conditioning runs on this runtime, in registration order.
ARCHS = [f.arch for f in families() if any(s.runtime == "decoder_llm" for s in f.text)]


class TextTowers(nn.Module):
    """The loaded encoder under its slot name (the attribute LoRA text targets and the encode helper use)."""

    def __init__(self, slot: str, encoder: nn.Module):
        super().__init__()
        setattr(self, slot, encoder)


def _rules() -> None:
    """Header rules per known size: the vision tensor marks a VL release (rules for VL files come first, since their
    language model has the plain LLM's tensors); the last layer present marks the depth."""
    sizes = {
        "qwen3vl_32b": ("qwen3_vl", 64, 5120, 151936), "qwen3vl_32b_h3": ("qwen3_vl", 50, 5120, 151936),
        "qwen3vl_8b": ("qwen3_vl", 36, 4096, 151936), "qwen3vl_4b": ("qwen3_vl", 36, 2560, 151936), "qwen3vl_2b": ("qwen3_vl", 28, 2048, 151936),
        "qwen25vl_7b": ("qwen2_5_vl", 28, 3584, 152064), "qwen25vl_3b": ("qwen2_5_vl", 36, 2048, 151936),
        "qwen35_9b": ("qwen3_5", 32, 4096, 248320), "qwen35_4b": ("qwen3_5", 32, 2560, 248320), "qwen35_2b": ("qwen3_5", 24, 2048, 248320),
        "qwen3_32b": ("qwen3", 64, 5120, 151936), "qwen3_14b": ("qwen3", 40, 5120, 151936), "qwen3_8b": ("qwen3", 36, 4096, 151936),
        "qwen3_4b": ("qwen3", 36, 2560, 151936), "qwen3_06b": ("qwen3", 28, 1024, 151936),
    }
    marker = {"qwen3": "self_attn.q_norm.weight", "qwen3_vl": "self_attn.q_norm.weight", "qwen2_5_vl": "self_attn.q_proj.bias",
              "qwen3_5": "linear_attn.A_log"}
    for subtype, (fam, layers, hidden, vocab) in sizes.items():
        def text(prefix: str) -> list[dict[str, Any]]:
            return [{"name": f"{prefix}embed_tokens.weight", "shape": [vocab, hidden]},
                    {"name": f"{prefix}layers.{layers - 1}.input_layernorm.weight", "shape": [hidden]},
                    {"name": f"{prefix}layers.0.{marker[fam]}"}]

        desc = f"{FAMILIES[fam].title} text encoder ({subtype})"
        if fam in ("qwen3_vl", "qwen2_5_vl", "qwen3_5"):
            vision = {"name": "visual.patch_embed.proj.weight"}
            g.model_rule("text_encoder", subtype=subtype, prefixes=["model."], tensors=[*text("language_model."), vision], description=desc)
            g.model_rule("text_encoder", subtype=subtype, prefixes=[""], tensors=[*text("model."), vision], description=desc)
        if fam != "qwen3_vl" or subtype == "qwen3vl_32b_h3":
            g.model_rule("text_encoder", subtype=subtype, prefixes=["model.", "model.language_model.", ""], tensors=text(""),
                         description=desc)


_rules()

# Text encoders Graft downloads for a family's slot: the starter files (starters.toml), pinned. A template's open slot
# (`*` with the slot's sub-type) that no installed file fits names one of these and offers it.
_DOWNLOADS = (
    ("qwen3vl-8b-int8", "Qwen3-VL-8B text encoder (int8)", "qwen3vl_8b", "Comfy-Org/Qwen-Image-2.1",
     "aacf31a6d48e707f352ecba714cee0680da3479b", "text_encoders/qwen3vl_8b_int8_convrot.safetensors", 9350798360,
     "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f",
     {"name": "qwen-research", "url": "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE",
      "note": "read the licence before commercial use"}),
    ("qwen3vl-4b-int8", "Qwen3-VL-4B text encoder (int8)", "qwen3vl_4b", "Comfy-Org/Krea-2",
     "588feaf955b08b9ac4723eeb751752ab045dba71", "text_encoders/qwen3vl_4b_int8_convrot.safetensors", 4858559240,
     "32de113cbf8282b02cbff0794b637b9d6676da09314a1db5a30bcea9bf4ee01c",
     {"name": "krea-2-community-license", "url": "https://huggingface.co/krea/Krea-2-Turbo/blob/main/LICENSE.pdf",
      "note": "read the licence before commercial use"}),
    ("qwen3-4b", "Qwen3-4B text encoder", "qwen3_4b", "Comfy-Org/Z-Image-Turbo",
     "6fc90a3b1b653e935a0d175e260736de25b84df5", "split_files/text_encoders/qwen_3_4b.safetensors", 8044982048,
     "6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a",
     {"name": "apache-2.0", "url": "https://www.apache.org/licenses/LICENSE-2.0"}),
)
for _id, _title, _subtype, _repo, _rev, _path, _size, _sha, _license in _DOWNLOADS:
    g.declare_model(id=_id, title=_title, kind="text_encoder", arch=_subtype, license=_license,
                    description=f"{_title} for the families whose text slot reads {_subtype}.",
                    huggingface={"repo": _repo, "revision": _rev, "patterns": [_path]},
                    files=[{"path": _path, "size": _size, "sha256": _sha}])


def _subtype_label(subtype: str) -> str:
    """`qwen3vl_8b` -> `Qwen3-VL-8B`, `qwen3_06b` -> `Qwen3-0.6B`."""
    fam = family_of_subtype(subtype)
    if fam is None:
        return subtype
    size = subtype[len(FAMILIES[fam].short) + 1:].split("_")[0]
    size = ("0." + size[1:] if size.startswith("0") else size).upper()
    return f"{FAMILIES[fam].title}-{size}"


# Text encoders of other runtimes, by a tensor only they have (any key prefix).
_OTHER_KINDS = (("text_model.encoder.layers.", "a CLIP text encoder"), ("encoder.block.0.layer.0.SelfAttention.q.weight", "a T5 encoder"))


def _refuse_other_kind(name: str, path: Path, family: str) -> None:
    """A CLIP or T5 file picked for a decoder-LLM slot: say what the file is and which encoder the family needs."""
    if path.suffix.lower() != ".safetensors":
        return
    try:
        from safetensors import safe_open

        with safe_open(str(path), "pt") as f:
            keys = list(f.keys())
    except Exception:  # noqa: BLE001 - not readable here: inspect() reports it
        return
    what = next((label for marker, label in _OTHER_KINDS if any(marker in k for k in keys)), None)
    if what is None:
        return
    spec = find_family(family)
    want = " or ".join(dict.fromkeys(_subtype_label(s.subtype) for s in decoder_slots(family))) or "a decoder-LLM"
    raise g.UserError(f"{name} is {what}; {spec.title if spec else family} needs a {want} text encoder")


def _slot_for(arch: str, info: EncoderInfo) -> TextSlot:
    slots = decoder_slots(arch)
    if not slots:
        raise g.UserError(f"{arch} has no decoder-LLM text slot; LoadTextEncoder serves {', '.join(ARCHS) or 'no family yet'}")
    for slot in slots:
        if slot.subtype == info.subtype:
            return slot
    for slot in slots:
        if family_of_subtype(slot.subtype) == info.family:
            return slot
    want = ", ".join(s.subtype for s in slots)
    raise g.UserError(f"this is a {info.subtype} text encoder ({FAMILIES[info.family].title}); {arch} takes {want}")


def _layers(slot: TextSlot, info: EncoderInfo) -> int:
    if "max_layers" in slot.options:
        return min(int(slot.options["max_layers"]), info.layers)
    recipe_id = slot.options.get("recipe")
    if not recipe_id:
        return info.layers
    try:
        return needed_layers(get_recipe(recipe_id), info.layers)
    except LookupError:
        return info.layers


def _bytes(path: Path, info: EncoderInfo, layers: int, storage: str) -> int:
    per_layer = (path.stat().st_size - info.vocab * info.hidden * _BYTES.get(info.storage, 2)) / max(1, info.layers)
    if storage != "auto":
        per_layer *= _BYTES[storage] / _BYTES.get(info.storage, 2)
    return int(info.vocab * info.hidden * 2 + per_layer * layers)


@g.node(
    id="LoadTextEncoder",
    version="1.0",
    title="Load text encoder",
    category="loaders/text-encoders",
    keywords=["CLIPLoader", "qwen text encoder", "llm text encoder", "qwen3", "qwen3-vl", "qwen2.5-vl", "qwen3.5", "load clip"],
    description="Load a decoder-LLM text encoder (Qwen3, Qwen3-VL, Qwen2.5-VL, Qwen3.5; bf16, fp16 or fp8 safetensors) for a model family. "
                "Only the layers the family's conditioning reads are built; the vision tower and lm_head are not loaded. "
                "device auto runs the encoder on the CPU when it does not fit the free accelerator memory; stream offloads it layer by layer.",
    type_params={"A": g.arch(from_input="family")},
    inputs=[
        In("file", "ModelFile<text_encoder>",
           widget=g.w.model("text_encoder", arch_from=("family", {a: decoder_slots(a)[0].subtype for a in ARCHS}))),
        In("family", "String", default=ARCHS[0] if ARCHS else "", choices=ARCHS or None, const_only=True,
           description="The model family this encoder conditions (its text slot decides the recipe and depth)."),
        In("mmproj", "ModelFile<text_encoder>", optional=True, advanced=True,
           description="Vision projector of a GGUF encoder (GGUF text encoders land later)."),
        In("storage", "String", default="auto", choices=STORAGE, advanced=True,
           description="Storage of the linear weights (auto: as the file). Compute is bf16."),
        In("device", "String", default="auto", choices=DEVICES, advanced=True,
           description="auto: the accelerator when it fits the free memory, else the CPU; stream: offloaded layer by layer; cpu: never on the card."),
        In("vision", "String", default="auto", choices=["auto", "off"], advanced=True,
           description="Load the vision tower of a VL encoder when images are wired (auto); off never loads it."),
        g.residency_input(),
    ],
    outputs=[Out("clip", "Clip<A>", label="CLIP")],
    device="cpu",
    cache="memory",
    comfy=g.comfy("CLIPLoader", inputs={"clip_name": "file"}, outputs=["clip"], widgets=["file"]),
)
def load_text_encoder(ctx: g.Context, *, file: g.ModelFileRef, family: str, storage: str, device: str, vision: str,
                      mmproj: g.ModelFileRef | None = None, residency: str = "auto") -> dict:
    if storage not in STORAGE or device not in DEVICES or vision not in ("auto", "off"):
        raise g.UserError(f"storage must be one of {STORAGE}, device one of {DEVICES} and vision auto or off; "
                          f"got {storage!r}, {device!r}, {vision!r}")
    if mmproj is not None:
        raise g.Unsupported("a vision projector (mmproj) belongs to GGUF text encoders, which this loader does not read yet")
    if not family:
        raise g.UserError("choose the model family this text encoder is for")
    path = ctx.resolve_model(file)
    _refuse_other_kind(file.name or path.name, path, family)
    slots = decoder_slots(family)
    prefer = family_of_subtype(slots[0].subtype) if slots else None
    try:
        info = inspect(path, prefer=prefer)
    except (NotAnEncoder, WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{file.name or path.name}: {err}") from err
    slot = _slot_for(family, info)
    if slot.subtype != info.subtype:
        ctx.log.warning("%s is %s, %s's %s slot expects %s", file.name or path.name, info.subtype, family, slot.name, slot.subtype)
    layers = _layers(slot, info)
    nbytes = _bytes(path, info, layers, storage)
    tag = f"{storage}:L{layers}"
    desc = component(LOADER, "text encoder", ref=file, path=path, identity=file_identity(file, path), dtype=tag, arch=family, nbytes=nbytes,
                     encoder=info.family, subtype=info.subtype, slot=slot.name, layers=layers, storage=storage, file_storage=info.storage,
                     quant=info.quant, compute_dtype="bf16", device="gpu" if device == "stream" else device,
                     vision=vision, **({"memory_mode": "sequential_offload"} if device == "stream" else {}))
    desc = g.with_residency(desc, residency)
    ctx.log.info("text encoder %s: %s %s, %d of %d layers, file storage %s%s, held as %s, about %.2f GB, device %s",
                 file.name or path.name, FAMILIES[info.family].title, info.subtype, layers, info.layers, info.storage,
                 f" ({info.quant})" if info.quant else "", storage, nbytes / 1e9, device)
    ctx.models.get(desc["key"], load=lambda: g.loaders.lookup(LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch=family,
                   residency=residency)
    return {"clip": handle(desc)}


@g.model_loader(LOADER)
def build_text_encoder(descriptor: dict[str, Any]) -> TextTowers:
    from graft_core.text.load import STORAGES, build

    info = inspect(descriptor["path"], prefer=descriptor.get("encoder"))
    encoder = build(info, descriptor["path"], layers=int(descriptor["layers"]), device="cpu", storage=STORAGES[descriptor.get("storage", "auto")])
    return TextTowers(descriptor.get("slot", "text"), encoder)
