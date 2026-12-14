"""LoRA key-name vocabularies of the DiT families: which file names reach which live module, and how fused rows map.

LoRA files for one network come in two naming worlds: the reference (original checkpoint) module names that kohya,
musubi-tuner, ai-toolkit (`diffusion_model.`), DiffSynth-Studio and ComfyUI-style trainers use, and the diffusers names
that diffusers / PEFT trainers use. A family's network uses one of them; `vocab_index` adds the other world's names to
its LoRA index (`targets.ComponentIndex`), including the row maps where one world fuses what the other splits
(reference `qkv` vs diffusers `to_q` / `to_k` / `to_v`), stores halves in another order (MiniMax-H3 `fc1`
`[gate; value]` vs diffusers `[value; gate]`) or interleaves rows per head (DiffSynth files keep a checkpoint's
`[head: q k v]` rows). Flattened kohya / musubi names need nothing here: every name the index has also resolves in
its underscored form.

The tables are ported from diffusers 0.43 `loaders/lora_conversion_utils.py` (Apache-2.0, Copyright The HuggingFace
Team): `_convert_non_diffusers_z_image_lora_to_diffusers`, `_convert_non_diffusers_qwen_lora_to_diffusers`,
`_convert_non_diffusers_anima_lora_to_diffusers`, `_convert_non_diffusers_flux2_lora_to_diffusers` and
`_convert_kohya_flux2_lora_to_diffusers`, `_convert_non_diffusers_flux3_lora_to_diffusers`,
`_convert_non_diffusers_krea2_lora_to_diffusers`, `_convert_non_diffusers_minimax_h3_lora_to_diffusers` (the fal
Kontext converter is FLUX.1's, covered by the FLUX.1 trace in `targets`). They are rewritten as module-name
templates (`{n}` a block index, `{x:a|b}` one of the alternatives, `{rest}` any tail, another `{name}` one
dotted segment); no tensor is converted.

A family wires it in its `FamilySpec.lora`::

    from graft_core.loras import targets as t, vocab
    index = vocab.vocab_index("transformer", t.weight_shapes(meta_network), vocab.VOCABS["zimage"])
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from graft_core.loras.targets import ComponentIndex, Source, Target, direct_index

_DEFAULT = {"n": r"\d+", "rest": r".+"}  # a placeholder without alternatives: a block index, any tail, else one name
_PH = re.compile(r"\{(\w+)(?::([^}]*))?\}")


def _pattern(template: str) -> re.Pattern:
    out, pos, seen = [], 0, set()
    for m in _PH.finditer(template):
        out.append(re.escape(template[pos:m.start()]))
        name, alts = m.group(1), m.group(2)
        out.append(f"(?P={name})" if name in seen else f"(?P<{name}>{alts or _DEFAULT.get(name, '[A-Za-z0-9_]+')})")
        seen.add(name)
        pos = m.end()
    out.append(re.escape(template[pos:]))
    return re.compile("".join(out))


def _fill(template: str, groups: Mapping[str, str]) -> str:
    return _PH.sub(lambda m: groups[m.group(1)], template)


@dataclass(frozen=True)
class Same:
    """One module under two names."""

    ref: str
    live: str


@dataclass(frozen=True)
class Fused:
    """A reference module whose rows are the concatenation of logical parts (in `live` order when split).

    `live`: one diffusers template per part (the parts are separate modules there), or one template with `order`, the
    reference part index at each of its positions (one fused module, parts reordered: `(1, 0)` swaps two halves).
    `head_dim` with `styles`: files of those styles (`keys.file_style`) interleave the reference rows per head
    (`[head 0: part 0, part 1, ...][head 1: ...]`, `head_dim` rows each) instead of part after part.
    """

    ref: str
    live: tuple[str, ...]
    order: tuple[int, ...] | None = None
    head_dim: int | None = None
    styles: tuple[str, ...] = ()

    @property
    def parts(self) -> int:
        return len(self.order) if self.order is not None else len(self.live)


@dataclass(frozen=True)
class Subs:
    """Ordered substring renames of dotted names (`.a.` -> `.b.`), reference -> diffusers; inverted for the way back."""

    pairs: tuple[tuple[str, str], ...]

    def forward(self, name: str) -> str:
        s = f".{name}."
        for a, b in self.pairs:
            s = s.replace(a, b)
        return s[1:-1]

    def back(self, name: str) -> str:
        s = f".{name}."
        for a, b in reversed(self.pairs):
            s = s.replace(b, a)
        return s[1:-1]


@dataclass(frozen=True)
class Vocab:
    same: tuple[Same, ...] = ()
    fused: tuple[Fused, ...] = ()
    subs: Subs | None = None
    notes: str = ""
    _compiled: dict = field(default_factory=dict, compare=False, hash=False, repr=False)

    def pat(self, template: str) -> re.Pattern:
        p = self._compiled.get(template)
        if p is None:
            p = self._compiled[template] = _pattern(template)
        return p


# -- row maps ------------------------------------------------------------------------------------------------------

def _file_rows(sizes: list[int], head_dim: int | None) -> list[tuple[int, int]]:
    """(part, row in part) for every row of the reference module as a file stores it."""
    if head_dim is None:
        return [(j, r) for j, n in enumerate(sizes) for r in range(n)]
    if any(n % head_dim for n in sizes) or len(set(sizes)) != 1:
        raise ValueError(f"parts {sizes} are not whole heads of {head_dim}")
    heads = sizes[0] // head_dim
    return [(j, h * head_dim + r) for h in range(heads) for j in range(len(sizes)) for r in range(head_dim)]


def _runs(rows: list[int]) -> tuple[tuple[int, int, int], ...]:
    """(target row, source row, count) runs for target rows 0.. taking source rows `rows`."""
    out: list[list[int]] = []
    for t, s in enumerate(rows):
        if out and out[-1][0] + out[-1][2] == t and out[-1][1] + out[-1][2] == s:
            out[-1][2] += 1
        else:
            out.append([t, s, 1])
    return tuple(tuple(r) for r in out)


def _source(component: str, file_rows: list[tuple[int, int]], targets: list[tuple[str, tuple[int, ...], list[tuple[int, int]]]]) -> Source:
    """A Source whose file rows are `file_rows`; each target lists the (part, row) it holds at each of its rows."""
    where = {pr: i for i, pr in enumerate(file_rows)}
    out = []
    for module, shape, holds in targets:
        runs = _runs([where[pr] for pr in holds])
        out.append(Target(component, module, shape, None if runs == ((0, 0, len(file_rows)),) and len(targets) == 1 else runs))
    return Source(len(file_rows), out)


# -- building ------------------------------------------------------------------------------------------------------

def detect_live(shapes: Iterable[str], vocab: Vocab) -> str:
    """`diffusers` when the live names match the vocabulary's diffusers side more than its reference side."""
    names = list(shapes)
    live = sum(any(vocab.pat(t).fullmatch(n) for n in names) for f in vocab.fused for t in f.live[:1])
    live += sum(any(vocab.pat(s.live).fullmatch(n) for n in names) for s in vocab.same)
    ref = sum(any(vocab.pat(f.ref).fullmatch(n) for n in names) for f in vocab.fused)
    ref += sum(any(vocab.pat(s.ref).fullmatch(n) for n in names) for s in vocab.same)
    if vocab.subs is not None:
        live += sum(vocab.subs.back(n) != n for n in names)
        ref += sum(vocab.subs.forward(n) != n for n in names)
    return "diffusers" if live > ref else "reference"


def vocab_index(component: str, shapes: Mapping[str, tuple[int, ...]], vocab: Vocab, *, live: str = "auto",
                live_interleaved: bool = False, index: ComponentIndex | None = None) -> ComponentIndex:
    """The LoRA index of a network with live module `shapes`, plus the other naming world's names (module doc).

    `live`: `diffusers`, `reference` or `auto` (`detect_live`). `live_interleaved`: a reference-named network that
    keeps a checkpoint's per-head interleaved fused rows (then non-interleaved files are re-interleaved for it).
    """
    index = index or direct_index(component, shapes)
    side = detect_live(shapes, vocab) if live == "auto" else live
    if side not in ("diffusers", "reference"):
        raise ValueError(f"live must be diffusers, reference or auto, got {live!r}")
    names = list(shapes)
    for rule in vocab.same:
        have, want = (rule.live, rule.ref) if side == "diffusers" else (rule.ref, rule.live)
        pat = vocab.pat(have)
        for n in names:
            m = pat.fullmatch(n)
            if m:
                index.add((_fill(want, m.groupdict()),), index.sources[n])
    if vocab.subs is not None:
        for n in names:
            other = vocab.subs.back(n) if side == "diffusers" else vocab.subs.forward(n)
            if other != n:
                index.add((other,), index.sources[n])
    for rule in vocab.fused:
        (_fused_from_split if side == "diffusers" else _split_into_ref)(index, component, shapes, vocab, rule, live_interleaved)
    return index


def _fused_from_split(index: ComponentIndex, component: str, shapes: Mapping[str, tuple[int, ...]], vocab: Vocab,
                      rule: Fused, _live_interleaved: bool) -> None:
    """Diffusers-named network: the reference fused name lands in its live parts (or its reordered fused module)."""
    first = vocab.pat(rule.live[0])
    for n in list(shapes):
        m = first.fullmatch(n)
        if not m:
            continue
        groups = m.groupdict()
        mods = [_fill(t, groups) for t in rule.live]
        if any(x not in shapes for x in mods):
            continue
        ref = _fill(rule.ref, groups)
        if rule.order is None:
            sizes = [shapes[x][0] for x in mods]
            holds = [(mods[j], shapes[mods[j]], [(j, r) for r in range(sizes[j])]) for j in range(len(mods))]
        else:
            total = shapes[mods[0]][0]
            if total % rule.parts:
                continue
            size = total // rule.parts
            sizes = [size] * rule.parts
            holds = [(mods[0], shapes[mods[0]], [(j, r) for j in rule.order for r in range(size)])]
        index.add((ref,), _source(component, _file_rows(sizes, None), holds))
        if rule.head_dim:
            for style in rule.styles:
                index.add((ref,), _source(component, _file_rows(sizes, rule.head_dim), holds), style=style)


def _split_into_ref(index: ComponentIndex, component: str, shapes: Mapping[str, tuple[int, ...]], vocab: Vocab,
                    rule: Fused, live_interleaved: bool) -> None:
    """Reference-named network: diffusers part names land in their rows of the fused reference module."""
    from dataclasses import replace

    pat = vocab.pat(rule.ref)
    for n in list(shapes):
        m = pat.fullmatch(n)
        if not m:
            continue
        groups, shape = m.groupdict(), shapes[n]
        if shape[0] % rule.parts:
            continue
        size = shape[0] // rule.parts
        sizes = [size] * rule.parts
        live_rows = _file_rows(sizes, rule.head_dim if live_interleaved else None)  # what the live module holds per row
        mods = [_fill(t, groups) for t in rule.live]
        if rule.order is None:
            if live_interleaved:
                continue  # a split part would scatter over the fused rows: not supported (fails as unmatched)
            target = index.sources[n].targets[0]
            for j, mod in enumerate(mods):
                index.add((mod,), Source(size, [replace(target, into=(j * size, size))]))
        else:
            file_rows = [(j, r) for j in rule.order for r in range(size)]  # diffusers order of the parts
            index.add((mods[0],), _source(component, file_rows, [(n, shape, live_rows)]))
        if rule.head_dim:
            for style in rule.styles:
                file_rows = _file_rows(sizes, rule.head_dim)
                if file_rows != live_rows:
                    index.add((n,), _source(component, file_rows, [(n, shape, live_rows)]), style=style)
            if live_interleaved:
                index.add((n,), _source(component, _file_rows(sizes, None), [(n, shape, live_rows)]), style="default")


# -- the tables ----------------------------------------------------------------------------------------------------

_QKV = ("to_q", "to_k", "to_v")


def _zimage() -> Vocab:
    blocks = "{b:layers|noise_refiner|context_refiner}.{n}"
    return Vocab(same=(Same(f"{blocks}.attention.out", "{b}.{n}.attention.to_out.0"),),
                 fused=(Fused(f"{blocks}.attention.qkv", tuple(f"{{b}}.{{n}}.attention.{p}" for p in _QKV)),),
                 notes="reference qkv / out vs diffusers to_q, to_k, to_v / to_out.0; dot-format trainers resolve through "
                       "the underscored names")


def _anima() -> Vocab:
    pairs = (("adaln_modulation_self_attn.1", "norm1.linear_1"), ("adaln_modulation_self_attn.2", "norm1.linear_2"),
             ("adaln_modulation_cross_attn.1", "norm2.linear_1"), ("adaln_modulation_cross_attn.2", "norm2.linear_2"),
             ("adaln_modulation_mlp.1", "norm3.linear_1"), ("adaln_modulation_mlp.2", "norm3.linear_2"),
             ("self_attn.q_proj", "attn1.to_q"), ("self_attn.k_proj", "attn1.to_k"), ("self_attn.v_proj", "attn1.to_v"),
             ("self_attn.output_proj", "attn1.to_out.0"), ("cross_attn.q_proj", "attn2.to_q"), ("cross_attn.k_proj", "attn2.to_k"),
             ("cross_attn.v_proj", "attn2.to_v"), ("cross_attn.output_proj", "attn2.to_out.0"), ("mlp.layer1", "ff.net.0.proj"),
             ("mlp.layer2", "ff.net.2"))
    same = tuple(Same(f"blocks.{{n}}.{a}", f"transformer_blocks.{{n}}.{b}") for a, b in pairs)
    same += (Same("final_layer.adaln_modulation.1", "norm_out.linear_1"), Same("final_layer.adaln_modulation.2", "norm_out.linear_2"),
             Same("final_layer.linear", "proj_out"), Same("t_embedder.1.{rest:.+}", "time_embed.t_embedder.{rest}"),
             Same("t_embedding_norm", "time_embed.norm"), Same("x_embedder.proj.1", "patch_embed.proj"),
             Same("blocks.{n}.{rest:.+}", "transformer_blocks.{n}.{rest}"))
    return Vocab(same=same, notes="the llm_adapter is a separate component in diffusers (text_conditioner); not mapped")


def _flux2() -> Vocab:
    same = (Same("double_blocks.{n}.img_attn.proj", "transformer_blocks.{n}.attn.to_out.0"),
            Same("double_blocks.{n}.txt_attn.proj", "transformer_blocks.{n}.attn.to_add_out"),
            Same("double_blocks.{n}.img_mlp.0", "transformer_blocks.{n}.ff.linear_in"),
            Same("double_blocks.{n}.img_mlp.2", "transformer_blocks.{n}.ff.linear_out"),
            Same("double_blocks.{n}.txt_mlp.0", "transformer_blocks.{n}.ff_context.linear_in"),
            Same("double_blocks.{n}.txt_mlp.2", "transformer_blocks.{n}.ff_context.linear_out"),
            Same("single_blocks.{n}.linear1", "single_transformer_blocks.{n}.attn.to_qkv_mlp_proj"),
            Same("single_blocks.{n}.linear2", "single_transformer_blocks.{n}.attn.to_out"),
            Same("img_in", "x_embedder"), Same("txt_in", "context_embedder"),
            Same("time_in.in_layer", "time_guidance_embed.timestep_embedder.linear_1"),
            Same("time_in.out_layer", "time_guidance_embed.timestep_embedder.linear_2"),
            Same("guidance_in.in_layer", "time_guidance_embed.guidance_embedder.linear_1"),
            Same("guidance_in.out_layer", "time_guidance_embed.guidance_embedder.linear_2"),
            Same("final_layer.linear", "proj_out"), Same("final_layer.adaLN_modulation.1", "norm_out.linear"),
            Same("single_stream_modulation.lin", "single_stream_modulation.linear"),
            Same("double_stream_modulation_img.lin", "double_stream_modulation_img.linear"),
            Same("double_stream_modulation_txt.lin", "double_stream_modulation_txt.linear"),
            Same("sformer_blocks.{rest:.+}", "transformer_blocks.{rest}"))
    fused = (Fused("double_blocks.{n}.img_attn.qkv", tuple(f"transformer_blocks.{{n}}.attn.{p}" for p in _QKV)),
             Fused("double_blocks.{n}.txt_attn.qkv", tuple(f"transformer_blocks.{{n}}.attn.add_{p}_proj" for p in "qkv")))
    return Vocab(same=same, fused=fused, notes="kohya / musubi FLUX.2 files are reference names, flattened")


def _flux3() -> Vocab:
    return Vocab(subs=Subs(((".content_mode_blocks.", ".mode_blocks."), (".single_blocks.", ".single_transformer_blocks."),
                            (".q_proj.", ".attn.to_q."), (".k_proj.", ".attn.to_k."), (".v_proj.", ".attn.to_v."),
                            (".attn_out.", ".attn.to_out.0."), (".mlp_in.", ".ff.linear_in."), (".mlp_out.", ".ff.linear_out."))))


def _krea2() -> Vocab:
    attn = {"wq": "to_q", "wk": "to_k", "wv": "to_v", "wo": "to_out.0", "gate": "to_gate"}
    ff = {"gate": "ff.gate", "up": "ff.up", "down": "ff.down"}
    same = tuple(Same(f"blocks.{{n}}.attn.{a}", f"transformer_blocks.{{n}}.attn.{b}") for a, b in attn.items())
    same += tuple(Same(f"blocks.{{n}}.mlp.{a}", f"transformer_blocks.{{n}}.{b}") for a, b in ff.items())
    tf = "{k:layerwise_blocks|refiner_blocks}.{n}"
    same += tuple(Same(f"txtfusion.{tf}.attn.{a}", f"text_fusion.{{k}}.{{n}}.attn.{b}") for a, b in attn.items())
    same += tuple(Same(f"txtfusion.{tf}.mlp.{a}", f"text_fusion.{{k}}.{{n}}.{b}") for a, b in ff.items())
    same += tuple(Same(a, b) for a, b in (("first", "img_in"), ("last.linear", "final_layer.linear"), ("tmlp.0", "time_embed.linear_1"),
                                           ("tmlp.2", "time_embed.linear_2"), ("tproj.1", "time_mod_proj"), ("txtmlp.1", "txt_in.linear_1"),
                                           ("txtmlp.3", "txt_in.linear_2"), ("txtfusion.projector", "text_fusion.projector")))
    return Vocab(same=same)


def _minimax_h3() -> Vocab:
    same, fused = [], []
    for src, dst in (("blocks.{n}", "transformer_blocks.{n}"), ("token_refiner.blocks.{n}", "token_refiner.refiner_blocks.{n}")):
        fused.append(Fused(f"{src}.attn.qkv_proj", tuple(f"{dst}.attn.{p}" for p in _QKV), head_dim=128, styles=("diffsynth",)))
        fused.append(Fused(f"{src}.mlp.fc1", (f"{dst}.ff.net.0.proj",), order=(1, 0)))  # [gate; value] -> [value; gate]
        same += [Same(f"{src}.attn.out_proj", f"{dst}.attn.to_out.0"), Same(f"{src}.mlp.fc2", f"{dst}.ff.net.2"),
                 Same(f"{src}.adaln_proj.linear", f"{dst}.adaln_proj.linear")]
    same += [Same(a, b) for a, b in (("video_patch_proj", "proj_in"), ("audio_patch_proj", "audio_proj_in"), ("condition_proj", "context_embedder"),
                                      ("time_embedder.proj_in", "time_embedder.linear_1"), ("time_embedder.proj_out", "time_embedder.linear_2"),
                                      ("final_layer.adaln_proj.linear", "norm_out.linear"), ("final_layer.video_out", "proj_out"),
                                      ("final_layer.audio_out", "audio_proj_out"))]
    return Vocab(same=tuple(same), fused=tuple(fused),
                 notes="DiffSynth files keep the checkpoint's per-head interleaved qkv rows (128-wide heads)")


VOCABS: dict[str, Vocab] = {
    "zimage": _zimage(),
    "qwen_image": Vocab(notes="diffusers and reference names agree; kohya / musubi flattening resolves through the index"),
    "anima": _anima(),
    "flux2": _flux2(),
    "flux3": _flux3(),
    "krea2": _krea2(),
    "minimax_h3": _minimax_h3(),
}
