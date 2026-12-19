"""Text encoders outside the Qwen decoder-LLM families (models-plan T3), on the `spec.Recipe` contract of the text runtime.

Families (one module each): `gemma` (Gemma 3 12B of LTX-2 / 2.3 and Gemma 4 12B "unified" of LTX-2.5), `mistral`
(Mistral-Small-3 24B of FLUX.2 dev), `umt5` (umT5-XXL encoder of Wan), `t5gemma` (T5Gemma b-b-ul2 encoder of Stable
Audio 3) and `byt5` (byT5-small glyph encoder of HunyuanVideo 1.5). A family module reads a header (`detect`), builds
its transformers class on the meta device from the header's sizes plus the release configuration values it records
(`make`), names the file's tensors as the model's (`rename`), and drives one forward (`parts`, `call`).

Tokenizers come from the file when it embeds one (`spiece_model`, `tekken_model` or `tokenizer_json` U8 tensors, as
the ComfyUI and LTX single files do), else from tokenizer files next to the weights (`tokenize.from_files`), else from a GGUF
file's own vocabulary (transformers' GGUF tokenizer reader); they are
never vendored.

- `inspect(path) -> EncoderInfo`: family, prefix, depth, sizes, storage, quant format, subtype; no tensor data read.
- `load(path, layers=, device=, storage=) -> Encoder`: only `layers` blocks are built (a recipe's deepest tap,
  `registry.needed_layers`); the parts that are not the text encoder (vision and audio towers, decoders, lm_head,
  LTX's projection) are never read. Linears are filled through `components.quant` (fp8, nvfp4, int8 and GGUF stay as
  stored); compute is bf16 (fp16 overflows in T5).
- `encode(module, recipe, prompts) -> TextOutput`: the decoder-LLM runtime's taps, padding, truncation, batching
  rule and post modes (`text.run`), with the encoder's own tokenizer. Tap indexes follow transformers'
  `hidden_states` (0 the embedding output, i the output of block i - 1, the block count the final norm's output).
- Inside nodes: `load_handle(ctx, file, arch=, slot=)` (a `Clip` handle through the model manager) and
  `encode_with(ctx, clip, recipe, prompts)`.

`encoders.nodes` (imported with the core nodes) declares the registry header rules of these files (subtypes
`gemma3_12b`, `gemma4u_12b`, `mistral3_24b`, `umt5_xxl`, `t5gemma_b`, `byt5_small`); importing this package registers
the model loader. Family lanes own their recipes (SM8); each module offers the reference pipeline's format as a
starting point. GGUF files (llama.cpp or Hugging Face names) are read through `text.gguf` in Hugging Face names, so
every family module sees one naming. Owner: the TXB lane.
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from graft import module_device
from torch import nn

from graft_core.text.spec import Recipe, TextOutput

KIND_MODULES = ("gemma", "mistral", "umt5", "t5gemma", "byt5")
LOADER = "graft_core.text_encoder_t3"
STORAGES = {"auto": None, "bf16": torch.bfloat16, "fp16": torch.float16, "fp8_e4m3fn": torch.float8_e4m3fn}
EMBEDDED_TOKENIZERS = ("tokenizer_json", "tekken_model", "spiece_model")
_STORAGE = {"BF16": "bf16", "F16": "fp16", "F32": "fp32", "F8_E4M3": "fp8_e4m3fn", "F8_E5M2": "fp8_e5m2", "I8": "int8", "U8": "uint8"}
_LAYER = re.compile(r"(?:^|\.)(?:layers|block)\.(\d+)\.")


class NotAnEncoder(ValueError):
    """The header is not one of the encoder files this package reads."""


@dataclass
class EncoderInfo:
    """What a header says about an encoder file (no tensor data read)."""

    kind: str  # gemma3 | gemma4_unified | mistral | umt5 | t5gemma | byt5
    prefix: str  # text-model prefix in the file ("model.", "model.language_model.", "model.encoder.", "")
    layers: int  # blocks present in the file
    hidden: int
    vocab: int
    subtype: str
    has_norm: bool = True  # False: the file stops before the final norm (an identity norm stands in)
    storage: str = "unknown"  # dominant storage of the projection weights
    quant: str | None = None  # comfy_quant, scaled_fp8, gguf (formats components.quant reads)
    tokenizer: str | None = None  # embedded tokenizer tensor (EMBEDDED_TOKENIZERS), None = files next to the weights
    config: dict[str, Any] = field(default_factory=dict)  # transformers config values (sizes from the header)
    ignored: list[str] = field(default_factory=list)  # tensors that are not part of the text encoder
    meta: dict[str, Any] = field(default_factory=dict)
    gguf: bool = False
    hybrid: bool = False  # no linear-attention layers here (read by text.run's batching rule)

    @property
    def title(self) -> str:
        return _kind(self.kind).TITLES[self.kind]


def _kind(kind: str) -> Any:
    import importlib

    for name in KIND_MODULES:
        mod = importlib.import_module(f"{__name__}.{name}")
        if kind in mod.TITLES:
            return mod
    raise KeyError(f"no encoder family {kind!r}")


def kinds() -> list[Any]:
    import importlib

    return [importlib.import_module(f"{__name__}.{name}") for name in KIND_MODULES]


# --- header helpers shared by the family modules ---------------------------------------------------------------


def shape(info: Any) -> tuple[int, ...]:
    s = getattr(info, "shape", None)
    if s is None and isinstance(info, (tuple, list)):
        s = info[1]
    return tuple(int(d) for d in (s or ()))


def dtype(info: Any) -> str:
    return str(getattr(info, "dtype", None) or (info[0] if isinstance(info, (tuple, list)) else ""))


def storage_of(header: dict[str, Any], keys: list[str]) -> str:
    from collections import Counter

    counts = Counter(dtype(header[k]) for k in keys if k in header)
    if not counts:
        return "unknown"
    d = counts.most_common(1)[0][0]
    return _STORAGE.get(d, d.lower())


def quant_of(header: dict[str, Any], gguf: bool) -> str | None:
    if gguf:
        return "gguf"
    if any(k.endswith(".comfy_quant") for k in header):
        return "comfy_quant"
    if "scaled_fp8" in header or any(k.endswith((".scale_weight", ".weight_scale")) for k in header):
        return "scaled_fp8"
    return None


def layer_ids(names: list[str], pattern: str) -> list[int]:
    rx = re.compile(pattern)
    return sorted({int(m.group(1)) for k in names for m in [rx.match(k)] if m})


def embedded_tokenizer(header: dict[str, Any]) -> str | None:
    return next((k for k in EMBEDDED_TOKENIZERS if k in header), None)


def detect(header: dict[str, Any], meta: dict[str, Any] | None = None) -> EncoderInfo:
    """The family of a header (`state_dict.read_header` values or `(dtype, shape)` pairs)."""
    meta = dict(meta or {})
    for mod in kinds():
        info = mod.detect(header, meta)
        if info is not None:
            return info
    raise NotAnEncoder("not a Gemma 3 / Gemma 4 / Mistral-3 / umT5 / T5Gemma / byT5 text encoder")


def inspect(path: str | Path) -> EncoderInfo:
    """`detect` on a file's header; GGUF files are read in Hugging Face names (`text.gguf`)."""
    from graft_core.text.gguf import is_gguf, read_header

    header, meta = read_header(path)
    info = detect(header, meta)
    info.gguf = is_gguf(path)
    if info.gguf:
        info.quant = "gguf"
        info.meta["gguf.architecture"] = meta.get("gguf.architecture")
    return info


# --- building ----------------------------------------------------------------------------------------------------


class Encoder(nn.Module):
    """An encoder of this package: the transformers model (`model`), what the file says (`info`), the blocks built."""

    def __init__(self, model: nn.Module, info: EncoderInfo, built: int, compute_dtype: torch.dtype, path: str):
        super().__init__()
        self.model = model
        self.info = info
        self.built = built
        self.compute_dtype = compute_dtype
        self.path = path
        self._tokenizer = None

    @property
    def tokenizer(self) -> Any:
        if self._tokenizer is None:
            self._tokenizer = tokenizer_for(self.path, self.info)
        return self._tokenizer

    @tokenizer.setter
    def tokenizer(self, value: Any) -> None:
        self._tokenizer = value


def layer_of(model_key: str) -> int:
    m = _LAYER.search(model_key)
    return int(m.group(1)) if m else -1


def plan(info: EncoderInfo, header: dict[str, Any], layers: int) -> dict[str, tuple[str, ...]]:
    """File key -> model keys of the tensors a `layers`-block build reads."""
    mod = _kind(info.kind)
    out: dict[str, tuple[str, ...]] = {}
    for key in header:
        names = mod.rename(info, key)
        if not names:
            continue
        names = (names,) if isinstance(names, str) else tuple(names)
        if all(layer_of(n) < layers for n in names):
            out[key] = names
    return out


def build_model(info: EncoderInfo, layers: int) -> nn.Module:
    from graft_core.components.attention import hf_impl
    from graft_core.loading.meta import empty_module

    mod = _kind(info.kind)
    model = empty_module(lambda: mod.make(info, layers, hf_impl()))
    if not info.has_norm:  # the file stops before the final norm: its output is the unnormalised last block
        owner, _, leaf = mod.NORM.rpartition(".")
        setattr(model.get_submodule(owner) if owner else model, leaf, nn.Identity())
    return model


def load(path: str | Path, *, layers: int | None = None, device: str | torch.device = "cpu", storage: torch.dtype | None = None,
         compute_dtype: torch.dtype = torch.bfloat16, info: EncoderInfo | None = None) -> Encoder:
    """Build the encoder of `path` with `layers` blocks (default: all the file has)."""
    from graft_core.components.quant import policy
    from graft_core.loading.meta import LoadError
    from graft_core.loading.quant import load_quantized
    from graft_core.text.gguf import read_header, read_quant_state

    info = info or inspect(path)
    mod = _kind(info.kind)
    n = info.layers if layers is None else max(1, min(int(layers), info.layers))
    header, meta = read_header(path)
    wanted = plan(info, header, n)
    model = build_model(info, n)
    prefixes = sorted({k.rpartition(".")[0] + "." for k in wanted})
    raw = read_quant_state(path, prefixes=prefixes)
    state: dict[str, Any] = {}
    for key, tensor in raw.items():
        for name in wanted.get(key, ()):
            state[name] = tensor
    expected = set(model.state_dict().keys())
    missing, unexpected = sorted(expected - set(state)), sorted(set(state) - expected)
    if missing or unexpected:
        raise LoadError(f"{Path(path).name}: {info.kind} encoder state does not match ({len(missing)} missing {missing[:6]}, "
                        f"{len(unexpected)} unexpected {unexpected[:6]})")
    # a kind whose activations do not survive low-precision matmuls (umT5's outliers under per-tensor fp8 activation
    # scaling) computes dequantised unless the user chose a route (GRAFT_QUANT_COMPUTE)
    compute = getattr(mod, "COMPUTE", None) if policy.configured_mode() == "auto" else None
    load_quantized(model, state, device=device, compute_dtype=compute_dtype, storage=storage, compute=compute)
    mod.finish(model, info)
    return Encoder(model.eval().requires_grad_(False), info, n, compute_dtype, str(path))


def dry_report(path: str | Path, layers: int | None = None) -> dict[str, Any]:
    """Header against the network built for it on the meta device: missing / unexpected / mismatched keys, no data read
    (a captured header file works too). Quantised linears are compared by their logical shape."""
    from graft_core.components.quant import detect_scheme
    from graft_core.components.quant.formats import WEIGHT_CLASSES
    from graft_core.text.gguf import read_header

    info = inspect(path)
    n = info.layers if layers is None else min(int(layers), info.layers)
    header, meta = read_header(path)
    wanted = plan(info, header, n)
    specs = {} if info.gguf else detect_scheme(_layer_header(header, wanted), meta, configs=_configs(path, header))
    shapes = {}
    for key, names in wanted.items():
        s = shape(header[key])
        spec = specs.get(key)
        cls = WEIGHT_CLASSES.get(spec.fmt) if spec is not None else None
        if cls is not None:
            s = tuple(cls.logical_shape({"weight": torch.empty(s, device="meta")}, spec))
        for name in names:
            shapes[name] = s
    with torch.device("meta"):
        model = build_model(info, n)
    want = {k: tuple(v.shape) for k, v in model.state_dict().items()}
    mismatched = sorted(f"{k}: file {shapes[k]}, network {want[k]}" for k in set(want) & set(shapes)
                        if shapes[k] != want[k] and not (info.gguf and len(shapes[k]) == len(want[k])))
    from collections import Counter

    return {"kind": info.kind, "subtype": info.subtype, "layers": n, "of": info.layers, "missing": sorted(set(want) - set(shapes)),
            "unexpected": sorted(set(shapes) - set(want)), "mismatched": mismatched,
            "formats": dict(Counter(s.fmt for s in specs.values())), "ignored": len(info.ignored), "tokenizer": info.tokenizer}


def _layer_header(header: dict[str, Any], wanted: dict[str, Any]) -> dict[str, Any]:
    """The header entries of the modules a build reads (weights with their scale and config tensors)."""
    owners = {k.rpartition(".")[0] for k in wanted}
    return {k: v for k, v in header.items() if k.rpartition(".")[0] in owners}


def _configs(path: str | Path, header: dict[str, Any]) -> dict[str, dict]:
    """Per-layer comfy_quant configs; a captured header has no tensor data, so it is detected from dtypes and suffixes."""
    from graft_core.components.quant import read_layer_configs

    if not any(k.endswith(".comfy_quant") for k in header):
        return {}
    try:
        return read_layer_configs(path)[0]
    except Exception:  # noqa: BLE001  (header-only capture)
        return {}


# --- tokenizers --------------------------------------------------------------------------------------------------

_tok_lock = threading.Lock()
_tok_cache: dict[tuple, Any] = {}


def embedded_bytes(path: str | Path, name: str) -> bytes:
    """The bytes of a U8 tensor (an embedded tokenizer or asset) of a safetensors file."""
    from safetensors import safe_open

    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.get_tensor(name).numpy().tobytes()


def tokenizer_for(path: str | Path, info: EncoderInfo) -> Any:
    """The tokenizer of an encoder file, built once per file (path, size, mtime)."""
    p = Path(path)
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime_ns, info.kind)
    with _tok_lock:
        tok = _tok_cache.get(key)
    if tok is None:
        tok = _kind(info.kind).tokenizer(p, info)
        with _tok_lock:
            _tok_cache[key] = tok
    return tok


def files_tokenizer(path: Path) -> Any:
    """A tokenizer from files next to the weights (a `tokenizer` folder beside the file, or the file's folder)."""
    from graft_core.text.tokenize import TokenizerError, from_files

    for folder in (path.parent / "tokenizer", path.parent / f"{path.stem}_tokenizer", path.parent):
        try:
            return from_files(folder)
        except TokenizerError:
            continue
    if path.suffix.lower() == ".gguf":  # the vocabulary llama.cpp's converter stored in the file's metadata
        from transformers import AutoTokenizer

        try:
            return AutoTokenizer.from_pretrained(str(path.parent), gguf_file=path.name)
        except Exception as err:  # noqa: BLE001 - transformers reads only some GGUF tokenizer models
            raise TokenizerError(f"{path.name}: no tokenizer files next to it and its GGUF vocabulary is not readable ({err})") from err
    raise TokenizerError(f"{path.name} embeds no tokenizer and no tokenizer files (tokenizer.json, tokenizer.model, "
                         "spiece.model) are next to it")


def spm_proto(buf: bytes) -> tuple[list[tuple[str, float, int]], bytes | None]:
    """(piece, score, type) of a SentencePiece ModelProto and its precompiled normaliser charsmap (field 3.2)."""
    import struct

    from graft_core.text.tokenize import _fields

    pieces, charsmap = [], None
    for num, wire, value in _fields(buf):
        if num == 1 and wire == 2:
            piece, score, kind = "", 0.0, 1
            for f, w, v in _fields(value):
                if f == 1:
                    piece = v.decode("utf-8")
                elif f == 2 and w == 5:
                    score = struct.unpack("<f", v)[0]
                elif f == 3:
                    kind = v
            pieces.append((piece, score, kind))
        elif num == 3 and wire == 2:
            for f, w, v in _fields(value):
                if f == 2 and w == 2:
                    charsmap = v
    return pieces, charsmap


def gemma_spm_tokenizer(buf: bytes) -> Any:
    """A Gemma SentencePiece (BPE with byte fallback) model as transformers' GemmaTokenizer, without the
    sentencepiece package: the vocabulary and scores from the proto, merges ordered by score (transformers'
    `generate_merges`), control and user-defined pieces as added tokens matched on the raw text (as in the
    release tokenizer.json)."""
    from tokenizers import AddedToken
    from transformers.models.gemma.tokenization_gemma import GemmaTokenizer
    from transformers.tokenization_utils_base import generate_merges

    pieces, _ = spm_proto(buf)
    vocab = {p: i for i, (p, _s, _k) in enumerate(pieces)}
    scores = {p: s for p, s, _k in pieces}
    if "\t" not in vocab and "<0x09>" in vocab:
        vocab["\t"] = vocab["<0x09>"]
    control = [p for p, _s, k in pieces if k in (2, 3)]
    user = [p for p, _s, k in pieces if k == 4]  # matched before BPE; whitespace runs among them also come from merges
    merges = generate_merges(vocab, scores, skip_tokens=set(control))
    tok = GemmaTokenizer(vocab=vocab, merges=merges)
    turn = {"<start_of_turn>", "<end_of_turn>"}
    tok.add_tokens([AddedToken(t, special=True, normalized=False) for t in control + [u for u in user if u in turn]], special_tokens=True)
    tok.add_tokens([AddedToken(t, special=False, normalized=False) for t in user if t not in turn])
    return tok


# --- running -----------------------------------------------------------------------------------------------------


class _Stop(Exception):
    pass


def _tokenize(tok: Any, recipe: Recipe, prompt: str, images: Any = None) -> Any:
    from graft_core.text.run import Tokens, plain_text

    rendered = recipe.render(plain_text(prompt), images, None)
    ids = list(tok(rendered.text, add_special_tokens=False)["input_ids"])
    if recipe.max_length is not None:
        ids = ids[: recipe.max_length]
    if recipe.drop_prefix == "system":
        if "prefix" not in rendered.extras:
            raise ValueError(f"recipe {recipe.id}: drop_prefix='system' needs the rendered prompt's extras['prefix']")
        prefix = len(tok(rendered.extras["prefix"], add_special_tokens=False)["input_ids"])
    else:
        prefix = int(recipe.drop_prefix)
    middle = None
    if recipe.padding == "middle":
        if "middle" not in rendered.extras:
            raise ValueError(f"recipe {recipe.id}: padding='middle' needs the rendered prompt's extras['middle']")
        middle = len(tok(rendered.extras["middle"], add_special_tokens=False)["input_ids"])
    return Tokens(ids, prefix, middle, rendered.extras.get("position_ids"), dict(rendered.extras))


@torch.inference_mode()
def forward_taps(module: Encoder, ids: torch.Tensor, mask: torch.Tensor | None, positions: torch.Tensor | None,
                 taps: list[tuple[int, str, int]]) -> list[torch.Tensor]:
    """The tapped hidden states of one forward (where: embed | layer | norm), stopping after the deepest."""
    mod = _kind(module.info.kind)
    embed, blocks, norm = mod.parts(module.model)
    got: dict[tuple[str, int], torch.Tensor] = {}
    deepest = max(taps, key=lambda t: (t[2], t[1] == "norm"))
    handles = []

    scale = getattr(mod, "embed_output", None)  # a family that scales the embedding outside its embedding module

    def hook(where: str, layer: int, last: bool):
        def fn(_mod, _inp, output):
            value = output[0] if isinstance(output, (tuple, list)) else output
            got[(where, layer)] = scale(module.model, value) if where == "embed" and scale is not None else value
            if last:
                raise _Stop

        return fn

    try:
        for _k, where, layer in {(t[1], t[2]): t for t in taps}.values():
            target = embed if where == "embed" else norm if where == "norm" else blocks[layer]
            handles.append(target.register_forward_hook(hook(where, layer, (where, layer) == (deepest[1], deepest[2]))))
        device = module_device(module.model)
        try:
            mod.call(module.model, ids.to(device), None if mask is None else mask.to(device=device, dtype=torch.long),
                     None if positions is None else positions.to(device))
        except _Stop:
            pass
    finally:
        for h in handles:
            h.remove()
    return [got[(where, layer)] for _k, where, layer in taps]


def pad_id(tok: Any) -> int:
    pid = getattr(tok, "pad_token_id", None)
    return int(pid) if pid is not None else 0


def encode(module: Encoder, recipe: Recipe, prompts: list[str] | str, images: list[Any] | None = None) -> TextOutput:
    """Encode `prompts` with `recipe` (the `text.run` contract; no image inputs on these encoders)."""
    from graft_core.text.api import NotReady
    from graft_core.text.run import _batches, _combine, _pad, _positions, _post, _target, _taps

    if images is not None and any(images):
        raise NotReady(f"{module.info.title} takes no image inputs here")
    if isinstance(prompts, str):
        prompts = [prompts]
    if recipe.positions != "default" and not _kind(module.info.kind).POSITIONS:
        raise ValueError(f"recipe {recipe.id}: {module.info.title} uses relative positions (positions must be default)")
    tok = module.tokenizer
    pid = pad_id(tok)
    toks = [_tokenize(tok, recipe, p) for p in prompts]
    longest = max(len(t.ids) for t in toks)
    lengths = [_target(recipe, len(t.ids), longest) for t in toks]
    taps = _taps(module, recipe)
    rows: list[Any] = [None] * len(toks)
    for group in _batches(module, recipe, lengths):
        width = max(lengths[i] for i in group)
        padded = [_pad(recipe, toks[i], width, pid) for i in group]
        ids = torch.tensor([p[0] for p in padded], dtype=torch.long)
        mask = torch.tensor([p[1] for p in padded], dtype=torch.bool)
        positions = _positions(recipe, mask, [toks[i].position_ids for i in group])
        states = forward_taps(module, ids, None if bool(mask.all()) else mask, positions, taps)
        for j, i in enumerate(group):
            rows[i] = (_combine(recipe, [s[j:j + 1] for s in states])[0].cpu(), mask[j], [s[j].cpu() for s in states])
    return _post(recipe, toks, rows)


# --- nodes -------------------------------------------------------------------------------------------------------


class Towers(nn.Module):
    """The loaded encoder under its slot name (the attribute `encode_with` and LoRA text targets use)."""

    def __init__(self, slot: str, encoder: nn.Module):
        super().__init__()
        setattr(self, slot, encoder)


_BYTES = {"bf16": 2, "fp16": 2, "fp32": 4, "fp8_e4m3fn": 1, "fp8_e5m2": 1, "int8": 1, "uint8": 1}


def nbytes(path: Path, info: EncoderInfo, layers: int, storage: str = "auto") -> int:
    """About the memory the built part takes (the file's size scaled to the blocks built and the storage asked)."""
    size = path.stat().st_size if path.is_file() else 0
    per = size / max(1, info.layers)
    if storage != "auto" and info.storage in _BYTES:
        per *= _BYTES[storage] / _BYTES[info.storage]
    return int(per * layers)


def load_handle(ctx: Any, file: Any, *, arch: str, slot: str = "text", layers: int | None = None, storage: str = "auto",
                device: str = "auto", residency: str = "auto", expect: tuple[str, ...] = ()) -> Any:
    """A `Clip` handle for an encoder file inside a node (`device`: auto | gpu | stream | cpu; `expect`: the
    encoder families the caller takes)."""
    import graft as g

    from graft_core.family.descriptor import component, file_identity, handle
    from graft_core.loading.state_dict import WeightsFormatError
    from graft_core.text.kinds import Kind, family_title, refuse

    if storage not in STORAGES or device not in ("auto", "gpu", "stream", "cpu"):
        raise g.UserError(f"storage must be one of {list(STORAGES)} and device auto, gpu, stream or cpu; got {storage!r}, {device!r}")
    path = ctx.resolve_model(file)
    name = getattr(file, "name", None) or path.name
    titles = " or ".join(_kind(k).TITLES[k] for k in expect) or "supported"
    needs = f"{family_title(arch)} needs a {titles} text encoder here"
    try:
        info = inspect(path)
    except NotAnEncoder as err:
        raise refuse(name, path, needs) from err
    except (WeightsFormatError, ValueError, KeyError) as err:
        raise g.Unsupported(f"{name}: {err}") from err
    if expect and info.kind not in expect:
        raise refuse(name, path, needs, Kind(info.subtype, info.title))
    n = info.layers if layers is None else max(1, min(int(layers), info.layers))
    size = nbytes(path, info, n, storage)
    desc = component(LOADER, "text encoder", ref=file, path=path, identity=file_identity(file, path), dtype=f"{storage}:L{n}",
                     arch=arch, nbytes=size, encoder=info.kind, subtype=info.subtype, slot=slot, layers=n, storage=storage,
                     file_storage=info.storage, quant=info.quant, compute_dtype="bf16", device="gpu" if device == "stream" else device,
                     **({"memory_mode": "sequential_offload"} if device == "stream" else {}))
    desc = g.with_residency(desc, residency)
    ctx.log.info("text encoder %s: %s %s, %d of %d blocks, file storage %s%s, about %.2f GB, device %s", path.name, info.title,
                 info.subtype, n, info.layers, info.storage, f" ({info.quant})" if info.quant else "", size / 1e9, device)
    # No `ctx.models.get` here: the encoder is built by `use_model` (`models.materialize`) when an encode needs it, so an
    # all-hit run of the text-encoder cache (text.cache) never loads it.
    return handle(desc)


def encode_with(ctx: Any, clip: Any, recipe: Recipe, prompts: list[str]) -> TextOutput:
    """`encode` through the model manager for a `load_handle` handle (device policy, patches)."""
    from graft_core.loading.memory import encoder_device
    from graft_core.loras.engine import use_model
    from graft_core.text.cache import cached_encode

    def run() -> TextOutput:
        slot = clip.descriptor.get("slot", "text")
        with use_model(ctx, clip, device=encoder_device(ctx, clip.descriptor)) as entry:
            return encode(getattr(entry.module, slot), recipe, prompts)

    return cached_encode(ctx, clip, recipe, prompts, None, None, run)


def declare_rules() -> None:
    """The registry header rules of these files (called once by `encoders.nodes`, which the core manifest imports)."""
    import graft as g

    for mod in kinds():
        for rule in mod.RULES:
            g.model_rule("text_encoder", **rule)


def _register_loader() -> None:
    import graft as g

    @g.model_loader(LOADER)
    def build_encoder(descriptor: dict[str, Any]) -> Towers:
        enc = load(descriptor["path"], layers=int(descriptor["layers"]), device="cpu", storage=STORAGES[descriptor.get("storage", "auto")])
        return Towers(descriptor.get("slot", "text"), enc)


_register_loader()
