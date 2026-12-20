"""LoadTextEncoder: the generic loader of decoder-LLM text encoders (Qwen3, Qwen3-VL, Qwen2.5-VL, Qwen3.5) for the
families whose text slot runs on the decoder runtime (`TextSlot.runtime == "decoder_llm"`), plus the registry header
rules that give these files their subtypes (the picker filters on them).

The output `Clip<A>` is bound to the chosen family; its descriptor names the slot (the tower attribute of the loaded
module), the encoder family, the layers built (a family's recipe taps decide how deep the decoder runs) and the
device policy. Family encode nodes call `graft_core.text.api.encode_with(ctx, clip, recipe, prompts)`.
"""

from __future__ import annotations

from typing import Any

import graft as g
from graft import In, Out
from torch import nn

from graft_core import downloads as _more_downloads  # noqa: F401  (the files Graft offers to download)
from graft_core.family.descriptor import component, file_identity, handle
from graft_core.family.registry import families
from graft_core.loading.state_dict import WeightsFormatError
from graft_core.text import loader
from graft_core.text.kinds import encoder_kind, family_title, refuse
from graft_core.text.loader import RELEASES, decoder_slots
from graft_core.text.registry import FAMILIES, NotAnEncoder, inspect

STORAGE = ["auto", "bf16", "fp8_e4m3fn"]
DEVICES = list(loader.DEVICES)


# Families whose text conditioning runs on this runtime, in registration order.
ARCHS = [f.arch for f in families() if any(s.runtime == "decoder_llm" for s in f.text)]
SUBTYPES = {a: decoder_slots(a)[0].subtype for a in ARCHS}  # the encoder each reads


class TextTowers(nn.Module):
    """The loaded encoder under its slot name (the attribute LoRA text targets and the encode helper use)."""

    def __init__(self, slot: str, encoder: nn.Module):
        super().__init__()
        setattr(self, slot, encoder)


def _rules() -> None:
    """Header rules per known size: the vision tensor marks a VL release (rules for VL files come first, since their
    language model has the plain LLM's tensors); the last layer present marks the depth."""
    marker = {"qwen3": "self_attn.q_norm.weight", "qwen3_vl": "self_attn.q_norm.weight", "qwen2_5_vl": "self_attn.q_proj.bias",
              "qwen3_5": "linear_attn.A_log"}
    for subtype, (fam, layers, hidden, vocab) in RELEASES.items():
        def text(prefix: str) -> list[dict[str, Any]]:
            return [{"name": f"{prefix}embed_tokens.weight", "shape": [vocab, hidden]},
                    {"name": f"{prefix}layers.{layers - 1}.input_layernorm.weight", "shape": [hidden]},
                    {"name": f"{prefix}layers.0.{marker[fam]}"}]

        desc = f"{FAMILIES[fam].title} text encoder ({subtype})"
        if fam in ("qwen3_vl", "qwen2_5_vl", "qwen3_5"):
            vision = {"name": "visual.patch_embed.proj.weight"}
            g.model_rule("text_encoder", subtype=subtype, prefixes=["model."], tensors=[*text("language_model."), vision], description=desc)
            g.model_rule("text_encoder", subtype=subtype, prefixes=[""], tensors=[*text("model."), vision], description=desc)
            # ComfyUI repacks: the language model at model.* and the vision tower at model.visual.*
            g.model_rule("text_encoder", subtype=subtype, prefixes=[""], tensors=[*text("model."), {"name": "model." + vision["name"]}],
                         description=desc)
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


@g.node(
    id="LoadTextEncoder",
    version="1.1",
    title="Load text encoder (Qwen3, Qwen-VL)",
    category="loaders/text-encoders",
    keywords=["CLIPLoader", "qwen text encoder", "llm text encoder", "qwen3", "qwen3-vl", "qwen2.5-vl", "qwen3.5", "load clip"],
    description="Load a decoder-LLM text encoder (Qwen3, Qwen3-VL, Qwen2.5-VL, Qwen3.5; bf16, fp16 or fp8 safetensors, or GGUF) for a model family. "
                "Only the layers the family's conditioning reads are built; lm_head is never loaded, a VL file's vision tower only when pictures are encoded. "
                "device auto runs the encoder on the CPU when it does not fit the free accelerator memory; stream offloads it layer by layer.",
    type_params={"A": g.arch(from_input_or_model_file=("family", "file"))},
    inputs=[
        In("file", "ModelFile<text_encoder>",
           widget=g.w.model("text_encoder", tuple(dict.fromkeys(SUBTYPES.values())), arch_from=("family", SUBTYPES))),
        In("family", "String", default="auto", choices=["auto", *ARCHS], arch_choices="text_encoder", const_only=True,
           description="The model family this encoder conditions (its text slot decides the recipe and depth). auto: from the file, and from "
                       "the model it is wired with when one encoder serves several families."),
        In("mmproj", "ModelFile<text_encoder>", optional=True, advanced=True,
           description="Vision tower of a GGUF VL encoder (its mmproj GGUF file), read when pictures are encoded."),
        In("weight_dtype", "String", default="auto", choices=STORAGE, advanced=True,
           description="Storage of the linear weights (auto: as the file). Compute is bf16.", was=["storage"]),
        In("device", "String", default="auto", choices=DEVICES, advanced=True,
           description="auto: the accelerator when it fits the free memory, else the CPU; stream: offloaded layer by layer; cpu: never on the card."),
        In("vision", "String", default="auto", choices=["auto", "off"], advanced=True,
           description="Load the vision tower of a VL encoder when images are wired (auto); off never loads it."),
        g.residency_input(),
    ],
    outputs=[Out("clip", "Clip<A>", label="Text encoder")],
    device="cpu",
    cache="memory",
    comfy=g.comfy("CLIPLoader", inputs={"clip_name": "file"}, outputs=["clip"], widgets=["file"]),
)
def load_text_encoder(ctx: g.Context, *, file: g.ModelFileRef, family: str, weight_dtype: str, device: str, vision: str,
                      mmproj: g.ModelFileRef | None = None, residency: str = "auto") -> dict:
    if family == "auto":  # the app has chosen already when the file or the wires tell; this is a file run by itself
        family = family_of_file(ctx, file)
    return {"clip": loader.load_text_encoder(ctx, file, arch=family, weight_dtype=weight_dtype, device=device, vision=vision, mmproj=mmproj,
                                             residency=residency)}


def family_of_file(ctx: g.Context, file: g.ModelFileRef) -> str:
    """The one family whose text slot reads this file; a refusal that names the choices when several do."""
    path = ctx.resolve_model(file)
    kind = encoder_kind(path)
    fits = [a for a, subtype in SUBTYPES.items() if kind is not None and kind.id == subtype]
    if len(fits) == 1:
        return fits[0]
    if fits:
        raise g.UserError(f"{file.name or path.name} serves {' and '.join(family_title(a) for a in fits)}: set family to {' or '.join(fits)}")
    raise refuse(file.name or path.name, path, "set family to the model it is for", kind)


@g.model_loader(loader.LOADER)
def build_text_encoder(descriptor: dict[str, Any]) -> TextTowers:
    return TextTowers(descriptor.get("slot", "text"), loader.build_encoder(descriptor))


LLM_STORAGE = ["auto", "bf16", "fp8_e4m3fn"]


@g.node(
    id="LoadLLM",
    version="1.1",
    title="Load LLM (Qwen)",
    category="loaders/llm",
    keywords=["llm loader", "language model", "qwen3", "qwen3.5", "qwen3-vl", "prompt enhancer model", "text generation"],
    description="Load a decoder LLM (Qwen3, Qwen3.5, and the language models of Qwen3-VL and Qwen2.5-VL; bf16, fp16 or fp8 safetensors) "
                "for text generation. All layers and lm_head are loaded (a file without lm_head uses the input embeddings, as the "
                "small releases tie them); sampling defaults and end tokens come from a generation_config.json beside the file. "
                "Text encoder files of the same models load here too.",
    inputs=[
        In("file", "ModelFile<text_encoder>", widget=g.w.model("text_encoder", tuple(s for s in RELEASES if s != "qwen3vl_32b_h3"))),
        In("weight_dtype", "String", default="auto", choices=LLM_STORAGE, advanced=True,
           description="Storage of the linear weights (auto: as the file). Compute is bf16.", was=["storage"]),
        In("device", "String", default="auto", choices=DEVICES, advanced=True,
           description="auto: the accelerator when it fits the free memory, else streamed; stream: offloaded layer by layer; cpu: never on the card."),
        g.residency_input(),
    ],
    outputs=[Out("llm", "Opaque<graft.core.llm>", label="LLM")],
    device="cpu",
    cache="memory",
)
def load_llm_node(ctx: g.Context, *, file: g.ModelFileRef, weight_dtype: str, device: str, residency: str = "auto") -> dict:
    from graft_core.text.generate import LOADER as LLM_LOADER

    if weight_dtype not in LLM_STORAGE or device not in DEVICES:
        raise g.UserError(f"weight_dtype must be one of {LLM_STORAGE} and device one of {DEVICES}; got {weight_dtype!r}, {device!r}")
    path = ctx.resolve_model(file)
    try:
        info = inspect(path)
    except NotAnEncoder as err:
        raise refuse(file.name or path.name, path, "Load LLM needs a Qwen language model (Qwen3, Qwen3.5, Qwen3-VL or Qwen2.5-VL)") from err
    except (WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{file.name or path.name}: {err}") from err
    nbytes = loader.encoder_bytes(path, info, info.layers, weight_dtype)  # the whole file: every layer, lm_head when it has one
    desc = component(LLM_LOADER, "LLM", ref=file, path=path, identity=file_identity(file, path), dtype=weight_dtype, arch="", nbytes=nbytes,
                     encoder=info.family, subtype=info.subtype, layers=info.layers, storage=weight_dtype, file_storage=info.storage,
                     quant=info.quant, compute_dtype="bf16", device="gpu" if device == "stream" else device,
                     memory_mode="sequential_offload" if device == "stream" else None)
    desc = g.with_residency(desc, residency)
    ctx.log.info("LLM %s: %s %s, %d layers, lm_head %s, held as %s, about %.2f GB, device %s", file.name or path.name,
                 FAMILIES[info.family].title, info.subtype, info.layers, "in the file" if info.lm_head else "tied to the embeddings",
                 weight_dtype, nbytes / 1e9, device)
    ctx.models.get(desc["key"], load=lambda: g.lookup_loader(LLM_LOADER)(desc), bytes_hint=nbytes, label=desc["name"], arch="",
                   residency=residency)
    return {"llm": handle(desc)}


@g.model_loader("graft_core.llm")
def build_llm(descriptor: dict[str, Any]) -> nn.Module:
    from graft_core.text.generate import load_llm

    return load_llm(descriptor["path"], storage=descriptor.get("storage", "auto"), prefer=descriptor.get("encoder"))
