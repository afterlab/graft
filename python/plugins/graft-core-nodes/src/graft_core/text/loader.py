"""Text encoder files: what one is (`inspect_encoder`) and a handle for one in a loader node (`load_text_encoder`).

Two runtimes drive the encoders: the decoder LLMs (`text.registry`, `text.load`: Qwen3, Qwen3-VL, Qwen2.5-VL, Qwen3.5) and the others
(`text.encoders`: Gemma, Mistral-3, umT5, T5Gemma, byT5). The file decides which one it is, and the handle's loader tells
`text.api.encode_with`; a family's code names neither."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g

from graft_core.family.descriptor import component, file_identity, handle
from graft_core.family.registry import TextSlot, find_family
from graft_core.loading.state_dict import WeightsFormatError, shards
from graft_core.text import encoders, registry
from graft_core.text.kinds import EncoderKind, encoder_kind, family_title, refuse, subtype_label
from graft_core.text.registry import FAMILIES, NotAnEncoder, family_of_subtype, get_recipe, needed_layers

LOADER = "graft_core.text_encoder"  # the decoder LLMs' loader (text.nodes); encoders.LOADER is the others'
WEIGHT_DTYPES = ("auto", "bf16", "fp16", "fp8_e4m3fn")
DEVICES = ("auto", "gpu", "stream", "cpu")
_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1, "uint8": 1}

EncoderInfo = registry.EncoderInfo | encoders.EncoderInfo

# Sub-type -> (encoder family, layers, hidden, vocabulary) of the decoder releases the registry tells apart.
RELEASES = {
    "qwen3vl_32b": ("qwen3_vl", 64, 5120, 151936), "qwen3vl_32b_h3": ("qwen3_vl", 50, 5120, 151936),
    "qwen3vl_8b": ("qwen3_vl", 36, 4096, 151936), "qwen3vl_4b": ("qwen3_vl", 36, 2560, 151936), "qwen3vl_2b": ("qwen3_vl", 28, 2048, 151936),
    "qwen25vl_7b": ("qwen2_5_vl", 28, 3584, 152064), "qwen25vl_3b": ("qwen2_5_vl", 36, 2048, 151936),
    "qwen35_27b": ("qwen3_5", 64, 5120, 248320), "qwen35_9b": ("qwen3_5", 32, 4096, 248320), "qwen35_4b": ("qwen3_5", 32, 2560, 248320), "qwen35_2b": ("qwen3_5", 24, 2048, 248320),
    "qwen3_32b": ("qwen3", 64, 5120, 151936), "qwen3_14b": ("qwen3", 40, 5120, 151936), "qwen3_8b": ("qwen3", 36, 4096, 151936),
    "qwen3_4b": ("qwen3", 36, 2560, 151936), "qwen3_1.7b": ("qwen3", 28, 2048, 151936), "qwen3_06b": ("qwen3", 28, 1024, 151936),
}


def inspect_encoder(path: str | Path, *, prefer: str | None = None) -> EncoderInfo:
    """What a text encoder file is, from its header (safetensors or GGUF): `family` (`qwen3_vl`, `mistral`, `umt5`, ...), `subtype`,
    `layers`, `hidden`, `vocab`, `storage`, `quant`. `prefer`: the decoder family to read it as when its tensors fit several.
    Raises `NotAnEncoder` (a ValueError) for any other file."""
    try:  # first: Gemma's layers read like a Qwen3 model's
        return encoders.inspect(path)
    except NotAnEncoder:
        return registry.inspect(path, prefer=prefer)


def decoder_slots(arch: str) -> list[TextSlot]:
    """The text slots of a model family that a decoder LLM fills."""
    spec = find_family(arch)
    return [] if spec is None else [s for s in spec.text if s.runtime == "decoder_llm"]


def encoder_bytes(path: Path, info: EncoderInfo, layers: int, weight_dtype: str = "auto") -> int:
    """About the memory `layers` layers and the embeddings (held in 16 bits) take, the linears stored as `weight_dtype`."""
    size = sum(p.stat().st_size for p in shards(path)) if path.is_dir() else path.stat().st_size if path.is_file() else 0
    per_layer = max(0.0, size - info.vocab * info.hidden * _BYTES.get(info.storage, 2)) / max(1, info.layers)
    if weight_dtype != "auto" and info.storage in _BYTES:  # quantised layers stay as they are
        per_layer *= _BYTES[weight_dtype] / _BYTES[info.storage]
    return int(info.vocab * info.hidden * 2 + per_layer * layers)


def vision_projector(path: Path, name: str = "", *, gemma: bool = False) -> Path:
    """`path`, checked to be the GGUF vision file (mmproj) of a Qwen VL encoder, or of Gemma 4."""
    from graft_core.text.gguf import GGUFMapError, is_gguf, plan_for

    name = name or path.name
    try:
        plan = plan_for(path) if is_gguf(path) else None
    except (GGUFMapError, ValueError, OSError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    if plan is None or plan.arch != "clip":
        raise g.UserError(f"{name} is not a GGUF vision projector (mmproj); wire the encoder's mmproj file here")
    if (plan.params.get("projector") == "gemma4") != gemma:
        raise g.Unsupported(f"{name} is the vision projector of {'another model, not of Gemma 4' if gemma else 'Gemma 4, not of a Qwen VL encoder'}")
    return path


def _title(family: str) -> str:
    return FAMILIES[family].title if family in FAMILIES else encoders.title_of(family)


def _kind(info: EncoderInfo) -> EncoderKind:
    return EncoderKind(info.subtype, subtype_label(info.subtype) if info.family in FAMILIES else _title(info.family))


def needed(arch: str, expect: tuple[str, ...] = ()) -> str:
    """"Qwen-Image 2.1 needs a Qwen3-VL-8B text encoder", for a file of another kind."""
    if expect:
        return f"{family_title(arch)} needs a {' or '.join(_title(f) for f in expect)} text encoder here"
    want = " or ".join(dict.fromkeys(subtype_label(s.subtype) for s in decoder_slots(arch)))
    return f"{family_title(arch)} needs a {want or 'supported'} text encoder"


def _slot_for(slots: list[TextSlot], info: EncoderInfo, name: str, path: Path, needs: str) -> TextSlot:
    for slot in slots:
        if slot.subtype == info.subtype:
            return slot
    # Another release of the slot's encoder family is another width: the model cannot take its states. A file of no
    # known release (a cut or tiny one) is tried.
    for slot in slots:
        same_width = info.subtype not in RELEASES or slot.subtype not in RELEASES or RELEASES[info.subtype][2] == RELEASES[slot.subtype][2]
        if family_of_subtype(slot.subtype) == info.family and same_width:
            return slot
    raise refuse(name, path, needs, _kind(info))


def _slot_layers(slot: TextSlot, layers: int) -> int:
    if "max_layers" in slot.options:
        return min(int(slot.options["max_layers"]), layers)
    recipe_id = slot.options.get("recipe")
    if not recipe_id:
        return layers
    try:
        return needed_layers(get_recipe(recipe_id), layers)
    except LookupError:
        return layers


def load_text_encoder(ctx: g.Context, file: g.ModelFileRef, *, arch: str, slot: str = "text", family: str | None = None, layers: int | None = None,
                      weight_dtype: str = "auto", device: str = "auto", residency: str = "auto", expect: tuple[str, ...] = (),
                      vision: str | None = None, mmproj: g.ModelFileRef | None = None) -> g.ModelHandle:
    """The `Clip<arch>` handle of a text encoder file, for a loader node. Nothing is loaded yet: `encode_with` builds the encoder
    when it needs it, so a run whose prompts are all cached never does.

    - `expect`: the encoder families (`inspect_encoder(...).family`) the caller takes. Without it the file must fit one of the
      decoder-LLM slots `arch` registered (`FamilySpec.text`), whose name, recipe and depth are used;
    - `slot`: the name of the encoder in the loaded module (LoRA files and `encode_with` use it), when no registered slot names it;
    - `family`: the decoder family to read the file as when its tensors fit several;
    - `layers`: how many to build (default: what the slot's recipe reads, else all);
    - `weight_dtype`: `auto` (as the file), `bf16`, `fp16`, `fp8_e4m3fn`; `device`: `auto`, `gpu`, `stream` (layer by layer), `cpu`;
    - `vision`: `auto` loads a VL file's vision tower on the first picture, `off` never; `mmproj`: the tower of a GGUF encoder.

    A file of another kind raises `graft.UserError` saying what it is and what is needed."""
    if weight_dtype not in WEIGHT_DTYPES or device not in DEVICES:
        raise g.UserError(f"storage must be one of {list(WEIGHT_DTYPES)} and device one of {list(DEVICES)}; got {weight_dtype!r}, {device!r}")
    if vision not in (None, "auto", "off"):
        raise g.UserError(f"vision must be auto or off, got {vision!r}")
    path = ctx.resolve_model(file)
    name = file.name or path.name
    slots = [] if expect else decoder_slots(arch)
    needs = needed(arch, expect)
    try:
        info = inspect_encoder(path, prefer=family or (family_of_subtype(slots[0].subtype) if slots else None))
    except NotAnEncoder as err:
        raise refuse(name, path, needs) from err
    except (WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    decoder = info.family in FAMILIES
    if expect and info.family not in expect:
        raise refuse(name, path, needs, _kind(info))
    if slots:
        found = _slot_for(slots, info, name, path, needs)
        if found.subtype != info.subtype:
            ctx.log.warning("%s is %s, %s's %s slot expects %s", name, info.subtype, arch, found.name, found.subtype)
        slot, layers = found.name, _slot_layers(found, info.layers) if layers is None else layers
    elif decoder and not expect:
        raise g.UserError(f"{arch} has no decoder-LLM text slot")
    if mmproj is not None and not decoder:
        raise g.UserError(f"{name} is a {_title(info.family)} text encoder, which takes no vision file (mmproj)")
    vision_file = vision_projector(ctx.resolve_model(mmproj), mmproj.name) if mmproj is not None else None
    n = info.layers if layers is None else max(1, min(int(layers), info.layers))
    nbytes = encoder_bytes(path, info, n, weight_dtype)
    tag = f"{weight_dtype}:L{n}" + (f":mm{file_identity(mmproj, vision_file)[:16]}" if vision_file else "")
    desc = component(LOADER if decoder else encoders.LOADER, "text encoder", ref=file, path=path, identity=file_identity(file, path), dtype=tag,
                     arch=arch, nbytes=nbytes, encoder=info.family, subtype=info.subtype, slot=slot, layers=n, storage=weight_dtype,
                     file_storage=info.storage, quant=info.quant, compute_dtype="bf16", device="gpu" if device == "stream" else device,
                     vision=(vision or "auto") if decoder else None, mmproj=str(vision_file) if vision_file else None,
                     memory_mode="sequential_offload" if device == "stream" else None)
    ctx.log.info("text encoder %s: %s %s, %d of %d layers, file storage %s%s, held as %s, about %.2f GB, device %s", name, _title(info.family),
                 info.subtype, n, info.layers, info.storage, f" ({info.quant})" if info.quant else "", weight_dtype, nbytes / 1e9, device)
    return handle(g.with_residency(desc, residency))


def build_encoder(descriptor: dict[str, Any]) -> Any:
    """The decoder encoder a `load_text_encoder` descriptor describes, on the CPU."""
    from graft_core.loading.storage import storage_dtype
    from graft_core.text.load import build

    info = registry.inspect(descriptor["path"], prefer=descriptor.get("encoder"))
    encoder = build(info, descriptor["path"], layers=int(descriptor["layers"]), device="cpu", storage=storage_dtype(descriptor.get("storage", "auto")))
    encoder.vision_policy = descriptor.get("vision", "auto")  # auto: the VL tower is attached on the first picture
    encoder.vision_file = descriptor.get("mmproj")  # a GGUF mmproj holds the tower instead of the encoder file
    return encoder


__all__ = ["EncoderInfo", "EncoderKind", "encoder_kind", "inspect_encoder", "load_text_encoder"]
