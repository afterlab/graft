"""LLM text generation (docs/contracts/families.md, "LLM generation"): the core every language model that writes text or
tokens runs on (prompt enhancers and captioners; the music and speech packs' LMs build their own `LLM`).

- `load_llm(path)` builds a causal LM from a single decoder-LLM file (the families of `text.registry`, and Gemma 4, through the same
  builders as the text encoders: all layers, `lm_head` kept or tied to the input embeddings, quantised storage through
  `components.quant`) with its tokenizer, end-of-sequence ids and the `generation_config.json` next to the file, if any.
- `generate(llm, ids, sampling, stop, on_token)` -> the new text: KV cache, greedy or temperature / top-k / top-p /
  min-p sampling from a seed, repetition penalty, end-of-sequence ids, stop strings (cut from the result and never
  streamed), text deltas streamed to `on_token`, `cancel` called before every token.
- `generate_ids(...)` the same on token ids (no tokenizer needed); `chat_ids(llm, prompt, system=)` renders one user
  turn with the release's chat template; `generate_with(ctx, handle, ...)` runs a LoadLLM handle inside a node (model
  manager, progress per token, cancel within one token).

Batch size is one. A pack whose LM is not a transformers decoder subclasses `LLM` and overrides `step` / `new_cache`.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import graft as g
import torch
from graft import is_out_of_memory, is_streamed, module_device
from torch import nn

from graft_core.text.api import NotReady

log = logging.getLogger("graft.text")
LOADER = "graft_core.llm"
# Subtypes whose release has a separate (untied) lm_head: a file of theirs without one is an encoder export.
UNTIED = frozenset({"qwen3_8b", "qwen3_14b", "qwen3_32b", "qwen3vl_8b", "qwen3vl_32b", "qwen3vl_32b_h3", "qwen25vl_7b", "qwen35_9b",
                    "qwen35_27b"})
# generation_config.json keys kept as sampling defaults (transformers names -> ours).
GENERATION_KEYS = {"max_new_tokens": "max_new_tokens", "temperature": "temperature", "top_p": "top_p", "top_k": "top_k",
                   "min_p": "min_p", "repetition_penalty": "repetition_penalty", "do_sample": "do_sample"}
PARTIAL = "\N{REPLACEMENT CHARACTER}"  # what decode gives for an unfinished UTF-8 character


@dataclass
class Sampling:
    """Resolved sampling settings. `greedy` (or temperature 0) takes the most likely token; otherwise temperature, then
    top-k (0 = off), top-p (1 = off) and min-p (0 = off) filter the distribution and one token is drawn with a
    generator seeded by `seed`. `repetition_penalty` as in transformers (1 = off). `cache` False recomputes the whole
    sequence every token. `eos`: ids that end generation (not part of the result). `logits_fn(ids, logits)`: a hook
    that may change the float32 logits of the next token (allowed-token masks of audio LMs)."""

    max_new_tokens: int = 512
    greedy: bool = False
    temperature: float = 1.0
    top_p: float = 1.0
    top_k: int = 0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    seed: int = 0
    cache: bool = True
    eos: tuple[int, ...] = ()
    logits_fn: Callable[[list[int], torch.Tensor], torch.Tensor] | None = None


SAMPLING_KEYS = tuple(f.name for f in fields(Sampling))


class TiedHead(nn.Module):
    """lm_head sharing the input embedding table (releases with tie_word_embeddings)."""

    def __init__(self, embed: nn.Module):
        super().__init__()
        object.__setattr__(self, "_embed", embed)  # not a submodule: the table is counted once

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        weight = self._embed.weight
        return nn.functional.linear(hidden, weight.to(device=hidden.device, dtype=hidden.dtype))


class SoftLimit(nn.Module):
    """lm_head of Gemma: no score goes past `limit`. In float32, because near the limit bf16 has no steps between the best tokens."""

    def __init__(self, head: nn.Module, limit: float):
        super().__init__()
        self.head = head
        self.limit = limit

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.head(hidden).float() / self.limit) * self.limit


class LLM(nn.Module):
    """A causal LM for `generate`: `model` (a transformers decoder taking `input_ids` / `cache`), `lm_head`, the
    tokenizer (an object with `decode` and `__call__`, or None for token-only LMs), end-of-sequence ids and
    sampling defaults (`generation`, keys of `Sampling`)."""

    def __init__(self, model: nn.Module, lm_head: nn.Module, *, tokenizer: Any = None, eos: Iterable[int] = (),
                 generation: dict[str, Any] | None = None, info: Any = None, source: str | Path | None = None):
        super().__init__()
        self.model = model
        self.lm_head = lm_head
        self.tokenizer = tokenizer
        self.eos = tuple(int(i) for i in eos)
        self.generation = dict(generation or {})
        self.info = info
        self.source = None if source is None else str(source)
        self.chat_template: str | None = None  # the file's own chat template (None: the tokenizer's)
        object.__setattr__(self, "_encoder", None)  # the text encoder this LM was built from (VL towers attach to it)
        object.__setattr__(self, "_look", None)  # pictures of the running generation (see `looking`)
        self.fast = False  # CUDA-graph decode step (see `set_fast`)
        self.cache_len = 0  # prompt + new tokens of the generation about to start (sizes a static cache)
        self.static = True  # a static KV cache on the accelerator (False after the cache refused this config)
        object.__setattr__(self, "_compiled", None)

    def new_cache(self) -> Any:
        """The KV cache of one generation: on the accelerator a static cache sized for it (fast or not, so both decode
        with the same attention kernels and a fast run gives the same text), else, with pictures or a config the static
        cache does not know, the dynamic one."""
        from transformers import DynamicCache

        if self.static and self.cache_len and self._look is None and module_device(self.model).type == "cuda":
            try:
                from transformers import StaticCache

                return StaticCache(config=self.model.config, max_cache_len=self.cache_len)
            except Exception as err:  # a config the static cache does not know: the dynamic one works for everything
                if is_out_of_memory(err):
                    raise
                log.warning("static KV cache unavailable (%s): using the dynamic cache", err)
                self.static = False
        return DynamicCache(config=self.model.config)

    def set_fast(self, on: bool) -> "LLM":
        """Fast decoding: the one-token decode step replayed as a CUDA graph (accelerator, static cache). The graph
        replays the same kernels as the eager step, so the text is the same; it saves the per-kernel launch cost, which
        pays off on long outputs (capturing costs some seconds on the first token). Pictures run eagerly."""
        self.fast = bool(on)
        return self

    def step(self, ids: torch.Tensor, cache: Any) -> torch.Tensor:
        """Logits `[1, vocab]` (float32) of the token after `ids` `[1, n]`; with a cache, `ids` are the tokens not
        in it yet and the cache is extended."""
        device = module_device(self.model)
        if self._look is not None:
            out = self._step_vl(ids, cache, device)
        else:
            call = self._decode_call(ids, cache, device)
            out = call(input_ids=ids.to(device), cache=cache, use_cache=cache is not None)
        return self.lm_head(out.last_hidden_state[:, -1:])[:, -1].float()

    def _decode_call(self, ids: torch.Tensor, cache: Any, device: Any) -> Callable[..., Any]:
        """The decoder call; a one-token step on the accelerator with a static cache goes through a compiled model. Not a
        streamed one: a recorded graph reads the weights where they were, and streamed blocks move. Nor one whose embedding table
        stays in host memory: nothing that begins on the processor is recorded, so compiling would only cost time."""
        table = getattr(self.model, "embed_tokens", None)
        if not (self.fast and not getattr(table, "host", False) and not is_streamed(self.model) and cache is not None and ids.shape[1] == 1
                and torch.device(device).type == "cuda" and type(cache).__name__ == "StaticCache"):
            return self.model
        if self._compiled is None:
            object.__setattr__(self, "_compiled", _Compiled(self.model))
        return self._compiled

    def _step_vl(self, ids: torch.Tensor, cache: Any, device: Any) -> Any:
        """One step through the multimodal wrapper: the first call (or every call without a cache) carries the
        pictures, later calls only the new tokens (the wrapper keeps the rotary offsets of the pictures)."""
        enc, (vision, types) = self._encoder, self._look
        vl = enc.vl
        first = cache is None or cache.get_seq_length() == 0
        kwargs: dict[str, Any] = {"input_ids": ids.to(device), "cache": cache, "use_cache": cache is not None}
        if first:
            n = ids.shape[1]
            kwargs["mm_token_type_ids"] = torch.tensor([list(types[:n]) + [0] * max(0, n - len(types))], dtype=torch.long, device=device)
            kwargs["attention_mask"] = torch.ones(1, n, dtype=torch.long, device=device)
            kwargs.update({k: v.to(device) for k, v in vision.items()})
        return vl(**kwargs)

    @contextlib.contextmanager
    def looking(self, family_inputs: tuple[dict[str, Any], list[int]]):
        """Generate with pictures: `(vision tensors, modality token types)` of the prompt ids (`text.vision.processing.expand`).
        The vision tower is attached to the encoder on first use (it needs a file that ships one)."""
        enc = self._encoder
        if enc is None:
            raise ValueError("this LLM was not built from a decoder-LLM file: no pictures")
        enc.ensure_vision()
        enc.visual.to(module_device(self.model))
        object.__setattr__(self, "_look", family_inputs)
        try:
            yield self
        finally:
            object.__setattr__(self, "_look", None)
            enc.visual.to("cpu")  # the tower is not in the model manager's accounting: it does not stay on the card


# ---- loading ----


def _storage(storage: torch.dtype | str | None) -> torch.dtype | None:
    if storage is None or isinstance(storage, torch.dtype):
        return storage
    from graft_core.loading.storage import storage_dtype

    return storage_dtype(storage)


def _lm_head(info: Any, path: Path, model: nn.Module, device: Any, storage: torch.dtype | None, *, kernels: bool = False,
             check: Callable[[], None] | None = None) -> nn.Module:
    from graft_core.loading.meta import empty_module
    from graft_core.loading.quant import load_quantized
    from graft_core.text.gguf import read_header, read_quant_state

    header, _meta = read_header(path)
    keys = [k for k in header if k.endswith("lm_head.weight") and not k.startswith("mtp.")]
    tied = not keys and info.subtype not in UNTIED
    if tied and kernels and getattr(model.embed_tokens, "host", False):  # the table stays in host memory: the head gets its own copy
        keys = [info.prefix + "embed_tokens.weight"]
    if keys:
        prefix = keys[0][: -len("weight")]
        state = {"lm_head." + k[len(prefix):]: v for k, v in read_quant_state(path, prefixes=[prefix], kernels=kernels).items()}

        class Head(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(info.hidden, info.vocab, bias=False)

        holder = empty_module(Head)
        load_quantized(holder, state, device=device, compute_dtype=torch.bfloat16, storage=storage, kernels=kernels, check=check)
        return holder.lm_head.eval().requires_grad_(False)
    if not tied:
        raise NotReady(f"{path.name} has no lm_head (a text-encoder export of {info.subtype}, whose release does not tie it to the "
                       "embeddings): generation needs the full model file")
    return TiedHead(model.embed_tokens)


def _generation_config(path: Path) -> tuple[dict[str, Any], list[int]]:
    """Sampling defaults and eos ids from `<stem>.generation_config.json` or `generation_config.json` beside the file."""
    for candidate in (path.with_name(path.stem + ".generation_config.json"), path.with_name("generation_config.json")):
        if candidate.is_file():
            try:
                raw = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            out = {ours: raw[theirs] for theirs, ours in GENERATION_KEYS.items() if theirs in raw}
            if "do_sample" in out:
                out["greedy"] = not out.pop("do_sample")
            eos = raw.get("eos_token_id")
            return out, [eos] if isinstance(eos, int) else list(eos or [])
    return {}, []


def default_eos(tok: Any) -> list[int]:
    """The chat end-of-turn and end-of-text ids of a tokenizer of Qwen or Gemma 4 (which waits for the answer to a call at `<|tool_response>`)."""
    out = []
    for name in ("<|im_end|>", "<|endoftext|>", "<turn|>", "<|tool_response>"):
        i = tok.convert_tokens_to_ids(name)
        if isinstance(i, int) and i != tok.unk_token_id:
            out.append(i)
    if getattr(tok, "eos_token_id", None) is not None and tok.eos_token_id not in out:
        out.append(int(tok.eos_token_id))
    return out


def load_llm(path: str | Path, *, device: str | torch.device = "auto", storage: torch.dtype | str | None = None, mmproj: str | Path | None = None,
             prefer: str | None = None, kernels: bool = False, check: Callable[[], None] | None = None) -> LLM:
    """Build the causal LM of a decoder-LLM file (Qwen3, Qwen3-VL and Qwen2.5-VL language models, Qwen3.5, Gemma 4). `device`: where the
    weights are put (auto = the CPU; the model manager moves them). `storage`: the dtype, or its `weight_dtype` label, the plain
    linear weights are re-stored in (None / auto: as the file). `mmproj`: the GGUF vision file of the model, read when pictures
    are shown to it (a file that ships its vision tower needs none). `prefer`: the decoder family to read the file as.

    `kernels`: the forms for writing long answers: GGUF linears as codes for torch's 4-bit kernel, the embedding table
    in host memory and the file's own chat template. The text is not the same to the last word as without it. `check` is called
    before every layer is loaded; raise in it to give the load up."""
    from graft_core.text import encoders
    from graft_core.text.gguf import read_header
    from graft_core.text.load import build
    from graft_core.text.loader import inspect_encoder, vision_projector
    from graft_core.text.registry import NotAnEncoder
    from graft_core.text.tokenize import tokenizer

    path = Path(path)
    info = inspect_encoder(path, prefer=prefer)
    gemma = info.family == "gemma4_unified"
    if isinstance(info, encoders.EncoderInfo) and not gemma:
        raise NotAnEncoder(f"{path.name} is a {info.title} text encoder: Qwen and Gemma 4 models write text here")
    tower = None if mmproj is None else str(vision_projector(Path(mmproj), gemma=gemma))
    where = "cpu" if device in (None, "auto") else device
    st = _storage(storage)
    if gemma:
        encoder = encoders.load(path, device=where, storage=st, info=info, kernels=kernels, check=check)
    else:
        encoder = build(info, path, device=where, storage=st, kernels=kernels, check=check)
    encoder.vision_file = tower
    head = _lm_head(info, path, encoder.model, where, st, kernels=kernels, check=check)
    if (limit := getattr(encoder.model.config, "final_logit_softcapping", None)) is not None:
        head = SoftLimit(head, float(limit))
    tok = encoder.tokenizer if gemma else tokenizer(info.tokenizer)
    generation, eos = _generation_config(path)
    llm = LLM(encoder.model, head, tokenizer=tok, eos=eos or default_eos(tok), generation=generation, info=info, source=path)
    object.__setattr__(llm, "_encoder", encoder)
    if kernels:
        llm.chat_template = read_header(path)[1].get("tokenizer.chat_template")
    return llm


class _Compiled:
    """`torch.compile(model, backend="cudagraphs")` for the one-token decode step: the traced step's own kernels
    replayed as a CUDA graph (replay needs stable input addresses, which the static cache and a fixed-size id tensor
    give). No kernel is regenerated or fused (inductor's reduce-overhead mode fuses norms and casts differently, which
    changed the greedy text), so the logits are those of the eager step. The first failure (a driver, an allocator
    setting such as expandable segments that the capture refuses, an op the tracer cannot take) turns compilation off
    for this model and the step runs eagerly; generation never fails on it. Running out of memory is not such a failure:
    it goes to the memory manager."""

    def __init__(self, model: nn.Module):
        self.model = model
        self.fn: Callable[..., Any] | None = None
        self.broken = False

    def __call__(self, **kwargs: Any) -> Any:
        if self.broken:
            return self.model(**kwargs)
        try:
            if self.fn is None:
                self.fn = torch.compile(self.model, backend="cudagraphs", fullgraph=False)
            return self.fn(**kwargs)
        except Exception as err:
            if is_out_of_memory(err):
                self.fn = None  # the next generation captures the step again
                raise
            log.warning("compiled decode step failed (%s: %s): running the decode step eagerly", type(err).__name__, str(err)[:200])
            self.broken = True
            return self.model(**kwargs)


# ---- generation ----


def resolve_sampling(llm: LLM, sampling: dict[str, Any] | None) -> Sampling:
    """`sampling` over the LLM's defaults over `Sampling`'s; unknown keys are refused."""
    given = dict(sampling or {})
    unknown = sorted(set(given) - set(SAMPLING_KEYS))
    if unknown:
        raise ValueError(f"unknown sampling settings {unknown} (known: {', '.join(SAMPLING_KEYS)})")
    merged = {**{k: v for k, v in llm.generation.items() if k in SAMPLING_KEYS}, **{k: v for k, v in given.items() if v is not None}}
    s = Sampling(**merged)
    s.eos = tuple(int(i) for i in (s.eos or llm.eos))
    s.max_new_tokens, s.top_k, s.seed = int(s.max_new_tokens), int(s.top_k), int(s.seed)
    s.temperature, s.top_p, s.min_p, s.repetition_penalty = float(s.temperature), float(s.top_p), float(s.min_p), float(s.repetition_penalty)
    if s.max_new_tokens < 0 or s.temperature < 0 or not 0 < s.top_p <= 1 or not 0 <= s.min_p < 1 or s.top_k < 0 or s.repetition_penalty <= 0:
        raise ValueError(f"sampling out of range: max_new_tokens {s.max_new_tokens} >= 0, temperature {s.temperature} >= 0, "
                         f"0 < top_p {s.top_p} <= 1, 0 <= min_p {s.min_p} < 1, top_k {s.top_k} >= 0, repetition_penalty "
                         f"{s.repetition_penalty} > 0")
    return s


def pick(logits: torch.Tensor, previous: list[int], s: Sampling, generator: torch.Generator | None) -> int:
    """The next token from float32 logits `[vocab]` (on the CPU)."""
    if s.repetition_penalty != 1.0 and previous:
        idx = torch.tensor(sorted(set(previous)), dtype=torch.long)
        score = logits[idx]
        logits = logits.clone()
        logits[idx] = torch.where(score < 0, score * s.repetition_penalty, score / s.repetition_penalty)
    if s.logits_fn is not None:
        logits = s.logits_fn(previous, logits)
    if s.greedy or s.temperature == 0.0:
        return int(torch.argmax(logits))
    logits = logits / s.temperature
    if 0 < s.top_k < logits.numel():
        kth = torch.topk(logits, s.top_k).values[-1]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if s.top_p < 1.0:
        ordered, order = torch.sort(logits, descending=True)
        probs = torch.softmax(ordered, dim=-1)
        drop = probs.cumsum(-1) - probs >= s.top_p  # the smallest head reaching top_p stays (the first token always)
        logits = logits.masked_fill(torch.zeros_like(drop).scatter(0, order, drop), float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if s.min_p > 0.0:
        probs = probs.masked_fill(probs < s.min_p * probs.max(), 0.0)
    return int(torch.multinomial(probs, 1, generator=generator))


def _ids(llm: LLM, ids: Any) -> list[int]:
    if isinstance(ids, str):
        if llm.tokenizer is None:
            raise ValueError("this LLM has no tokenizer: pass token ids")
        return list(llm.tokenizer(ids, add_special_tokens=False)["input_ids"])
    if isinstance(ids, torch.Tensor):
        if ids.dim() > 1 and ids.shape[0] != 1:
            raise ValueError(f"generate runs one sequence at a time, got ids of shape {tuple(ids.shape)}")
        return [int(i) for i in ids.reshape(-1).tolist()]
    return [int(i) for i in ids]


@torch.inference_mode()
def generate_ids(llm: LLM, ids: Any, sampling: dict[str, Any] | None = None, *, on_id: Callable[[int, list[int]], bool | None] | None = None,
                 cancel: Callable[[], None] | None = None) -> list[int]:
    """The new token ids after `ids` (a list, a `[1, n]` tensor or a string). `on_id(token, so_far)` after every token;
    a true return ends generation (the token stays). `cancel()` before every forward (raises to stop)."""
    s = resolve_sampling(llm, sampling)
    prompt = _ids(llm, ids)
    if not prompt:
        raise ValueError("generate needs at least one prompt token")
    llm.cache_len = len(prompt) + s.max_new_tokens
    generator = None if s.greedy or s.temperature == 0.0 else torch.Generator().manual_seed(s.seed)
    eos = set(s.eos)
    cache = llm.new_cache() if s.cache else None
    out: list[int] = []
    feed = prompt
    for _ in range(s.max_new_tokens):
        if cancel is not None:
            cancel()
        logits = llm.step(torch.tensor([feed], dtype=torch.long), cache)[0].cpu()
        token = pick(logits, prompt + out, s, generator)
        if token in eos:
            break
        out.append(token)
        if on_id is not None and on_id(token, out):
            break
        feed = [token] if cache is not None else prompt + out
    return out


def _held(text: str, stops: list[str]) -> int:
    """Characters at the end of `text` not streamed yet: an unfinished UTF-8 character or the start of a stop string."""
    n = len(text) - len(text.rstrip(PARTIAL))
    for stop in stops:
        for k in range(min(len(stop) - 1, len(text)), 0, -1):
            if text.endswith(stop[:k]):
                n = max(n, k)
                break
    return n


def _cut(text: str, stops: list[str]) -> int | None:
    hits = [i for i in (text.find(s) for s in stops) if i >= 0]
    return min(hits) if hits else None


def generate(llm: Any, ids: Any, sampling: dict, stop: list[str] | None = None, on_token: Callable[[str], None] | None = None, *,
             cancel: Callable[[], None] | None = None, progress: Callable[[int, int], None] | None = None) -> str:
    """The text generated after `ids` (token ids or a string), special tokens skipped. Generation ends at an eos id, at
    `max_new_tokens` or at the first stop string (cut, with what follows). `on_token(delta)` receives the text as it
    grows (never a partial stop string or a partial character). `progress(tokens, max_new_tokens)` after every token."""
    if llm.tokenizer is None:
        raise ValueError("this LLM has no tokenizer: use generate_ids")
    stops = [s for s in (stop or []) if s]
    total = resolve_sampling(llm, sampling).max_new_tokens
    sent = 0

    def decode(tokens: list[int]) -> str:
        return llm.tokenizer.decode(tokens, skip_special_tokens=True)

    def on_id(_token: int, so_far: list[int]) -> bool:
        nonlocal sent
        if progress is not None:
            progress(len(so_far), total)
        if not stops and on_token is None:
            return False
        text = decode(so_far)
        hit = _cut(text, stops)
        upto = hit if hit is not None else len(text) - _held(text, stops)
        if on_token is not None and upto > sent:
            on_token(text[sent:upto])
            sent = upto
        return hit is not None

    text = decode(generate_ids(llm, ids, sampling, on_id=on_id, cancel=cancel))
    hit = _cut(text, stops)
    if hit is not None:
        text = text[:hit]
    if on_token is not None and len(text) > sent:
        on_token(text[sent:])
    return text


def chat_ids(llm: LLM, prompt: str, *, system: str | None = None, **template: Any) -> list[int]:
    """One user turn (after an optional system turn) rendered with the LLM's chat template, else the release's, generation prompt
    added (`template`: chat-template switches such as `enable_thinking`)."""
    turns = ([{"role": "system", "content": system}] if system is not None else []) + [{"role": "user", "content": prompt}]
    if llm.chat_template is not None:
        template = {"chat_template": llm.chat_template, **template}
    text = llm.tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, **template)
    return list(llm.tokenizer(text, add_special_tokens=False)["input_ids"])


def generate_with(ctx: Any, handle: Any, ids: Any, sampling: dict, stop: list[str] | None = None,
                  on_token: Callable[[str], None] | None = None, *, look: Any = None, fast: bool = False,
                  writing: Callable[[LLM], contextlib.AbstractContextManager] | None = None) -> str:
    """`generate` for a LoadLLM handle inside a node: the model manager places it (the handle's `device`), progress is
    reported per token (activity `generate`, the text so far as the message), cancel is checked before every token.
    `look`: the pictures of the prompt, `(vision tensors, token types)` (`LLM.looking`); `fast`: `LLM.set_fast`;
    `writing(llm)`: a context held only while the text is written, inside the model's placement and after its vision tower
    is attached (an adapter such as a LoRA that must not stay on the shared model)."""
    from graft_core.loading.memory import encoder_device
    from graft_core.loras.engine import use_model

    seen: list[str] = []

    def stream(delta: str) -> None:
        seen.append(delta)
        if on_token is not None:
            on_token(delta)

    count = [0]

    def report(n: int, total: int) -> None:
        count[0] = n
        ctx.progress(n, max(total, 1), "generate", "".join(seen)[-200:] or None)

    with use_model(ctx, handle, device=encoder_device(ctx, handle.descriptor)) as entry:
        llm = entry.module
        llm.set_fast(fast)
        start = time.perf_counter()
        with (llm.looking(look) if look is not None else contextlib.nullcontext()), (writing(llm) if writing is not None else contextlib.nullcontext()):
            text = generate(llm, ids, sampling, stop, stream, cancel=ctx.check_cancelled, progress=report)
        took = time.perf_counter() - start
        ctx.log.info("generated %d tokens in %.1f s (%.1f tokens/s%s)", count[0], took, count[0] / max(took, 1e-9),
                     ", fast decode" if fast else "")
        return text


def prompt_ids(path: str | Path, prefer: str | None, system: str | None, user: str, pictures: list[Any], thinking: bool | None,
               history: Sequence[tuple[str, str]] = ()) -> tuple[list[int], Any]:
    """Token ids of one chat turn (system turn, pictures, user text, generation prompt) and, with pictures, the
    `(vision tensors, token types)` the LLM needs (`LLM.looking`). `history`: (user, assistant) turns before it (text only)."""
    from graft_core.text.recipe import chat
    from graft_core.text.registry import inspect
    from graft_core.text.tokenize import tokenizer

    info = inspect(path, prefer=prefer)
    if history:
        if pictures:
            raise ValueError("earlier turns are text only: show the pictures without them")
        tok = tokenizer(info.tokenizer)
        msgs = [{"role": "system", "content": system}] if system is not None else []
        for asked, answered in history:
            msgs += [{"role": "user", "content": asked}, {"role": "assistant", "content": answered}]
        msgs.append({"role": "user", "content": user})
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **({} if thinking is None else {"enable_thinking": thinking}))
        return list(tok(text, add_special_tokens=False)["input_ids"]), None
    rendered = chat(info.tokenizer, system=system, enable_thinking=thinking)(user, pictures)
    if not pictures:
        return list(tokenizer(info.tokenizer)(rendered.text, add_special_tokens=False)["input_ids"]), None
    from graft_core.text.vision.processing import expand

    ids, types, vision = expand(info.family, rendered.text, list(rendered.images))
    return ids, (vision, types)


def generate_text(ctx: g.Context, llm: g.ModelHandle, *, user: str, system: str | None = None, images: Sequence[Any] = (),
                  thinking: bool | None = None, sampling: dict[str, Any] | None = None, stop: list[str] | None = None,
                  on_token: Callable[[str], None] | None = None, fast: bool = False,
                  writing: Callable[[LLM], contextlib.AbstractContextManager] | None = None, history: Sequence[tuple[str, str]] = ()) -> str:
    """The answer of a loaded language model (an `Opaque<graft.core.llm>` handle) to one user turn, inside a node. The model's own
    chat template is used; progress and cancel are handled.

    - `images`: pictures shown before the text (tensors `[H, W, C]` in 0..1 or PIL images); the model file needs a vision tower;
    - `thinking`: switches the thinking mode of models that have one (None: the template's default);
    - `sampling`: `max_new_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`, `seed`, `greedy`, over the model's own
      defaults; `stop`: strings the text is cut at;
    - `on_token`: gets the text as it grows; `fast`: replays the decode step as a CUDA graph (same text, slow first call);
    - `writing(llm)`: a context held only while the text is written (`generate_with`);
    - `history`: (user, assistant) turns before this one, such as a worked example (text only)."""
    pictures = list(images)
    ids, look = prompt_ids(llm.descriptor["path"], llm.descriptor.get("encoder"), system, user, pictures, thinking, history)
    ctx.log.info("%s: %d prompt tokens, %d picture(s)%s", llm.descriptor.get("name", "LLM"), len(ids), len(pictures), ", fast decode" if fast else "")
    return generate_with(ctx, llm, ids, sampling or {}, stop, on_token, look=look, fast=fast, writing=writing)
