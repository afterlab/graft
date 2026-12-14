"""LLM text generation (docs/contracts/families.md, "LLM generation"): the core every language model that writes text or
tokens runs on (prompt enhancers and captioners; the music and speech packs' LMs build their own `LLM`).

- `load_llm(path)` builds a causal LM from a single decoder-LLM file (the families of `text.registry`, through the same
  builder as the text encoders: all layers, `lm_head` kept or tied to the input embeddings, quantised storage through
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

import json
from collections.abc import Callable, Iterable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import torch
from torch import nn

from graft_core.text.api import NotReady

LOADER = "graft_core.llm"
# Subtypes whose release has a separate (untied) lm_head: a file of theirs without one is an encoder export.
UNTIED = frozenset({"qwen3_8b", "qwen3_14b", "qwen3_32b", "qwen3vl_8b", "qwen3vl_32b", "qwen3vl_32b_h3", "qwen25vl_7b", "qwen35_9b"})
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

    def new_cache(self) -> Any:
        from transformers import DynamicCache

        return DynamicCache(config=self.model.config)

    def step(self, ids: torch.Tensor, cache: Any) -> torch.Tensor:
        """Logits `[1, vocab]` (float32) of the token after `ids` `[1, n]`; with a cache, `ids` are the tokens not
        in it yet and the cache is extended."""
        # the layers' device: a host-RAM quantised embedding table stays on the CPU and returns rows on the ids' device
        device = next((p.device for p in self.model.layers.parameters()), self.model.embed_tokens.weight.device)
        out = self.model(input_ids=ids.to(device), cache=cache, use_cache=cache is not None)
        return self.lm_head(out.last_hidden_state[:, -1:])[:, -1].float()


# ---- loading ----


def _storage(storage: Any) -> torch.dtype | None:
    if storage is None or isinstance(storage, torch.dtype):
        return storage
    from graft_core.text.load import STORAGES

    if storage not in STORAGES:
        raise ValueError(f"storage must be one of {', '.join(STORAGES)} or a torch dtype, not {storage!r}")
    return STORAGES[storage]


def _lm_head(info: Any, path: Path, model: nn.Module, device: Any, storage: torch.dtype | None) -> nn.Module:
    from graft_core.components.quant import load_quantized
    from graft_core.loading.meta import empty_module
    from graft_core.text.gguf import read_header, read_quant_state

    header, _meta = read_header(path)
    keys = [k for k in header if k.endswith("lm_head.weight") and not k.startswith("mtp.")]
    if keys:
        prefix = keys[0][: -len("weight")]
        state = {"lm_head." + k[len(prefix):]: v for k, v in read_quant_state(path, prefixes=[prefix]).items()}

        class Head(nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = nn.Linear(info.hidden, info.vocab, bias=False)

        holder = empty_module(Head)
        load_quantized(holder, state, device=device, compute_dtype=torch.bfloat16, storage=storage)
        return holder.lm_head.eval().requires_grad_(False)
    if info.subtype in UNTIED:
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
    """The chat end-of-turn and end-of-text ids of a Qwen-style tokenizer."""
    out = []
    for name in ("<|im_end|>", "<|endoftext|>"):
        i = tok.convert_tokens_to_ids(name)
        if isinstance(i, int) and i != tok.unk_token_id:
            out.append(i)
    if getattr(tok, "eos_token_id", None) is not None and tok.eos_token_id not in out:
        out.append(int(tok.eos_token_id))
    return out


def load_llm(path: Any, *, device: Any = "auto", storage: Any = None, mmproj: Any = None, prefer: str | None = None) -> LLM:
    """Build the causal LM of a decoder-LLM file (Qwen3, Qwen3-VL and Qwen2.5-VL language models, Qwen3.5; text only).
    `device`: where the weights are put (auto = the CPU; the model manager moves them). `storage`: a STORAGES name or
    a torch dtype the plain linear weights are re-stored in (None / auto: as the file)."""
    from graft_core.text.load import build
    from graft_core.text.registry import inspect
    from graft_core.text.tokenize import tokenizer

    if mmproj is not None:
        raise NotReady("picture input to LLM generation (a GGUF mmproj vision file) is not wired into the generation core yet")
    path = Path(path)
    info = inspect(path, prefer=prefer)
    where = "cpu" if device in (None, "auto") else device
    st = _storage(storage)
    encoder = build(info, path, device=where, storage=st)
    head = _lm_head(info, path, encoder.model, where, st)
    tok = tokenizer(info.tokenizer)
    generation, eos = _generation_config(path)
    return LLM(encoder.model, head, tokenizer=tok, eos=eos or default_eos(tok), generation=generation, info=info, source=path)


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
    """One user turn (after an optional system turn) rendered with the release's chat template, generation prompt
    added (`template`: chat-template switches such as `enable_thinking`)."""
    turns = ([{"role": "system", "content": system}] if system is not None else []) + [{"role": "user", "content": prompt}]
    text = llm.tokenizer.apply_chat_template(turns, tokenize=False, add_generation_prompt=True, **template)
    return list(llm.tokenizer(text, add_special_tokens=False)["input_ids"])


def generate_with(ctx: Any, handle: Any, ids: Any, sampling: dict, stop: list[str] | None = None,
                  on_token: Callable[[str], None] | None = None) -> str:
    """`generate` for a LoadLLM handle inside a node: the model manager places it (the handle's `device`), progress is
    reported per token (activity `generate`, the text so far as the message), cancel is checked before every token."""
    from graft_core.loading.memory import encoder_device
    from graft_core.loras.engine import use_model

    seen: list[str] = []

    def stream(delta: str) -> None:
        seen.append(delta)
        if on_token is not None:
            on_token(delta)

    def report(n: int, total: int) -> None:
        ctx.progress(n, max(total, 1), "generate", "".join(seen)[-200:] or None)

    with use_model(ctx, handle, device=encoder_device(ctx, handle.descriptor)) as entry:
        return generate(entry.module, ids, sampling, stop, stream, cancel=ctx.check_cancelled, progress=report)
