"""A step of the assistant (docs/contracts/assistant-step.md): read what is new in a conversation, write until the answer ends or calls tools."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, fields
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import graft as g
import torch

from graft_core.assistant.calls import Tool
from graft_core.assistant.session import SESSION, Open, running
from graft_core.assistant.template import Chat, Conversation, Picture, Written, chat_of, checked, picture_inputs
from graft_core.assistant.writing import PORTS, Sampling, Writing, again, vocabulary
from graft_core.text.api import NotReady
from graft_core.text.generate import LLM, load_llm

LOADER = "graft_core.assistant"
PART = 1024  # tokens read at once
SMALL_PART = 256  # after running out of memory
LONG = 64  # tokens from which a part can also be stopped between two layers
SMALL_CONTEXT = 16384  # when the card has no room for more
LEAST_ANSWER = 256  # tokens that must be left for an answer
MARGIN = 512 << 20


class ModelOutOfMemory(MemoryError):
    """Not enough memory, also with the least a step can do with. The worker adds what other programs hold to errors of this name."""


@dataclass(frozen=True)
class Request:
    model: str
    messages: list[dict[str, Any]]
    name: str = ""
    picture_file: str | None = None
    tools: list[dict[str, Any]] = field(default_factory=list)
    context: int = 2 * SMALL_CONTEXT
    new_tokens: int = 4096
    thinking: int = 0
    sampling: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def of(cls, params: dict[str, Any]) -> "Request":
        if unknown := sorted(params.keys() - {f.name for f in fields(cls)}):
            raise g.UserError(f"a step has no {', '.join(unknown)}")
        if missing := sorted({"model", "messages"} - params.keys()):
            raise g.UserError(f"a step needs {' and '.join(missing)}")
        out = cls(**{k: v for k, v in params.items() if v is not None})
        if not all(isinstance(n, int) and n >= low for n, low in ((out.context, 1), (out.new_tokens, 1), (out.thinking, 0))):
            raise g.UserError("context, new_tokens and thinking are numbers of tokens")
        if unknown := sorted(out.sampling.keys() - {f.name for f in fields(Sampling)}):
            raise g.UserError(f"sampling has no {', '.join(unknown)}")
        checked(out.messages)
        return out


def step(ctx: g.Context, *, so_far: dict[str, str] | None = None, **params: Any) -> dict[str, Any]:
    """One step. `so_far`: the text it has sent already, by port."""
    req = Request.of(params)
    if req.messages[-1]["role"] not in ("user", "tool") or not any(m["role"] == "user" for m in req.messages):
        raise g.UserError("a step answers the user or goes on after a tool: the last message must be one of theirs")
    return _Step(ctx, req, so_far or {}).run(write=True)


def prepare(ctx: g.Context, *, so_far: dict[str, str] | None = None, **params: Any) -> dict[str, Any]:
    """Load the model and read the messages, write nothing."""
    del so_far  # nothing is sent
    return _Step(ctx, Request.of(params), {}).run(write=False)


# ---- the model ----

_check: list[Callable[[], None]] = []  # of the step that loads: the loader is also called by the model manager, which knows no step


@g.model_loader(LOADER)
def build(descriptor: dict[str, Any]) -> LLM:
    try:
        return load_llm(descriptor["path"], mmproj=descriptor.get("mmproj"), kernels=True, check=_check[-1] if _check else None)
    except NotReady as err:
        raise g.ModelLoadError(f"{descriptor['name']} cannot write text: its file has no output layer") from err
    except (g.ModelLoadError, ValueError, KeyError, OSError) as err:
        raise g.ModelLoadError(f"{descriptor['name']} cannot be loaded, {Path(descriptor['path']).name}: {err}") from err


def _identity(path: str, name: str) -> str:
    try:
        stat = Path(path).stat()
    except OSError as err:
        raise g.ModelLoadError(f"The file of {name} is not there any more: {path}") from err
    return hashlib.sha256(f"{path}|{stat.st_size}|{stat.st_mtime_ns}".encode()).hexdigest()[:32]


def descriptor(req: Request) -> dict[str, Any]:
    name = req.name or Path(req.model).stem
    files = [req.model, *([req.picture_file] if req.picture_file else [])]
    key = ":".join([LOADER, *(_identity(f, name) for f in files)])
    return {"loader": LOADER, "key": key, "arch": "", "name": name, "path": req.model, "mmproj": req.picture_file,
            "bytes": int(Path(req.model).stat().st_size * 1.1)}  # until it is loaded; see _Step._model


def memory_bytes(config: Any, tokens: int) -> int:
    """What the model remembers of `tokens` tokens. Qwen4's sparse-attention layers also keep their indexer's key of every block of four tokens and
    the block that is not whole yet, its n-gram layer the convolution's last places and the last tokens."""
    kinds = list(getattr(config, "layer_types", None) or ["full_attention"] * config.num_hidden_layers)
    linear, out = kinds.count("linear_attention"), 0
    for n, kind in enumerate(kinds):
        layer = config.per_layer_config[n]
        held = min(tokens, config.sliding_window - 1 + PART) if kind == "sliding_attention" else 0 if kind == "linear_attention" else tokens
        out += 2 * layer.num_key_value_heads * layer.head_dim * held * 2
        if kind == "indexed_attention":
            group, width = config.indexer_compress_ratio, config.indexer_head_dim
            turned = int(config.head_dim * config.rope_parameters.get("partial_rotary_factor", 1.0))
            out += (-(-tokens // group) * width + group * (width + 2 * turned)) * 2
    if linear:
        keys, values = config.linear_num_key_heads * config.linear_key_head_dim, config.linear_num_value_heads * config.linear_value_head_dim
        out += linear * 4 * (config.linear_num_value_heads * config.linear_key_head_dim * config.linear_value_head_dim
                             + (2 * keys + values) * config.linear_conv_kernel_dim)
    for _ in getattr(config, "ple_layer_ids", None) or ():
        out += 2 * config.hc_count * config.hidden_size * (config.ple_conv_kernel_size - 1) * config.ngram_size + 8 * (config.ngram_size - 1)
    return out


def reading_bytes(config: Any, part: int, tokens: int) -> int:
    """What reading `part` tokens at once takes beside the weights and the memory, with `tokens` in the end. Measured with
    `python -m graft_core_dev.tiny.assistant_proof memory`: one layer at a time has its keys and values once for every head."""
    layers = [config.per_layer_config[n] for n in range(config.num_hidden_layers)]
    wide = config.hidden_size * getattr(config, "hc_count", 1)  # Qwen4 carries four streams from layer to layer
    return (200 << 20) + part * wide * 32 + tokens * 4 * (max(c.num_attention_heads * c.head_dim for c in layers) + part)


def routed(llm: Any) -> list[Any]:
    """The experts of a model whose blocks stay in host memory (Qwen4), with a cache of them on the card."""
    from graft_core.components.quant.experts import RoutedExperts

    return [m for m in llm.modules() if isinstance(m, RoutedExperts) and m.blocks]


def held_bytes(llm: Any, slots: int | None = None) -> int:
    """What the model takes on the card: its weights, and the caches of its experts with `slots` experts a layer (as they are set)."""
    experts = routed(llm)
    caches = {id(t) for e in experts for t in e.buffers(recurse=False)}
    weights = sum(t.numel() * t.element_size() for t in [*llm.parameters(), *llm.buffers()] if id(t) not in caches)
    return weights + sum((e.slots if slots is None else slots) * e.slot_bytes() for e in experts)


def pinned(experts: list[Any], device: Any) -> int:
    """Copy the experts the caches on the card do not hold when they are first made to pinned RAM, from where they come faster, when the RAM
    rule allows it: at least a quarter of the RAM and no less than 8 GB stay free beside them. Else, and for those the cache gives up later,
    they are read from the file. The bytes copied."""
    from graft import ram_info

    if torch.device(device).type != "cuda":
        return 0
    for e in experts:
        e.ready(device)
    for e in experts:
        if e.slots == e.num_experts:  # all of them on the card: the copies are not needed
            for b in e.host.values():
                b.pinned.clear()
    cold = [(e, [] if any(b.pinned for b in e.host.values()) else e.unpinned()) for e in experts]  # the rest when the cache is first made
    need, info = sum(len(rest) * e.expert_bytes() for e, rest in cold), ram_info()
    if not need or info.free - need < max(info.total // 4, 8 << 30):
        return 0
    return sum(e.pin(rest) for e, rest in cold)


def tower_bytes(llm: LLM) -> int:
    """What looking at a picture takes: the picture part of the model, and its work."""
    return (800 << 20) + sum(t.numel() * t.element_size() for t in llm._encoder.visual.parameters())


def _layers_in(path: str) -> int:
    """How many layers a load reads."""
    from graft_core.text.gguf import read_header

    shapes = ((name, tuple(getattr(v, "shape", None) or v[1])) for name, v in read_header(Path(path))[0].items())
    return max(1, sum(len(s) == 2 and name.endswith(".weight") and "embed_tokens" not in name and "visual." not in name for name, s in shapes))


# ---- one step ----


class _Step:
    def __init__(self, ctx: g.Context, req: Request, so_far: dict[str, str]):
        self.ctx, self.req, self.so_far = ctx, req, {p: so_far.get(p, "") for p in PORTS}
        self.name = req.name or Path(req.model).stem
        self.tools = [Tool.of(t) for t in req.tools]
        self.sampling = Sampling(**req.sampling)
        self.writing: Writing | None = None
        self.started = time.monotonic()
        self.seconds = {"load": 0.0, "read": 0.0, "first": 0.0, "write": 0.0}

    def run(self, *, write: bool) -> dict[str, Any]:
        for tight in (False, True):
            try:
                return self._run(write, tight)
            except Exception as err:
                if not g.is_out_of_memory(err):
                    raise
                self.ctx.log.warning("%s: out of memory%s: %s", self.name, " again" if tight else ", once more with the least it can do with", err)
                why = "\n".join([str(err), *getattr(err, "__notes__", ())])
            SESSION.release()  # out here the tensors of the failed try are gone too
        raise ModelOutOfMemory(f"Not enough memory for {self.name}\n{why}")

    # -- the model --

    def _model(self) -> Any:
        started, models = time.monotonic(), self.ctx.models
        desc = descriptor(self.req)
        SESSION.belongs_to(desc["key"])
        with self._loading():
            entry = models.materialize(g.ModelHandle(descriptor=desc, key=desc["key"], arch=""))
            if entry.module is None:  # its copy in RAM was dropped
                models.offload(entry.key, "cpu")
        entry.bytes = held_bytes(entry.module)  # its weights are not held in the form of the file
        self.seconds["load"] += time.monotonic() - started
        return entry

    @contextmanager
    def _loading(self) -> Iterator[None]:
        """Loads inside report how far they are and end when the step is stopped."""
        done = total = 0

        def check() -> None:
            nonlocal done, total
            self.ctx.check_cancelled()
            total = total or _layers_in(self.req.model)
            done += 1
            self.ctx.progress(min(done, total), total, "load")

        _check.append(check)
        try:
            yield
        finally:
            _check.pop()

    @contextmanager
    def _placed(self, entry: Any, need: int, whole: bool) -> Iterator[None]:
        """The model on the card: whole with `need` bytes beside it, or streamed."""
        from graft_core.loading.memory import memory_override

        models, coming, started = self.ctx.models, entry.tier != "gpu", time.monotonic()
        if coming:
            self.ctx.progress(0, 1, "place")
        with memory_override(self.ctx, None if whole else "sequential_offload"), self._loading(), \
                models.use(entry, workspace=max(1, self._beside(need)) if whole else need):
            free = _backend(models).free(0) if whole else None
            if free is not None and free < need:  # others left only until the manager's reserve was free
                models.trim(need)
            if coming:
                self.ctx.progress(1, 1, "place")
            self.seconds["load"] += time.monotonic() - started
            yield

    def _fits(self, entry: Any, need: int, slots: int | None) -> bool:
        """Whether the model is on the card whole with `need` bytes beside it; with `slots` experts a layer in the caches of its experts (and the
        work of making them)."""
        experts = routed(entry.module)
        if slots is None or not experts:
            return self.ctx.models.fits(self._beside(need), entry)
        # Asked of no model: the room counts what the model holds now (it is not in use between steps), so the work is what it would hold.
        return self.ctx.models.fits(held_bytes(entry.module, slots) + max(1, self._beside(need + max(e.work_bytes() for e in experts))))

    def _slots(self, entry: Any, experts: list[Any], need: int) -> int:
        """Experts a layer that the caches on the card hold: all of them when they fit beside `need`, else as many as fit. A cache that fits stays
        as it is unless a tenth of the experts more would fit: making it again takes seconds."""
        low, high = 1, experts[0].num_experts
        if self._fits(entry, need, high):
            return high
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (middle, high) if self._fits(entry, need, middle) else (low, middle)
        now = experts[0].slots
        return now if now <= low and low - now <= experts[0].num_experts // 10 and bool(experts[0].owner) else low

    @staticmethod
    def device_of(llm: LLM) -> Any:
        return g.module_device(llm.model)

    def _beside(self, need: int) -> int:
        """What to ask the manager for so that `need` is free: it keeps a reserve (a tenth of the card) itself, which counts."""
        capacity = _backend(self.ctx.models).capacity()
        return need if capacity is None else max(0, need + MARGIN - max(MARGIN, capacity // 10))

    # -- the conversation --

    def _conversation(self, chat: Chat, sees: bool) -> Conversation:
        messages = self.req.messages
        newest = max((n for n, m in enumerate(messages) if m["role"] == "user"), default=-1)
        turn = (newest, messages[newest]) if newest >= 0 else None
        if turn != SESSION.turn:
            SESSION.turn, SESSION.written = turn, []
        return chat.conversation(messages if turn else [*messages, {"role": "user", "text": "x"}], self.req.tools, thinking=self.req.thinking > 0, sees=sees,
                                 written=SESSION.written)

    def _begin(self, chat: Chat, talk: Conversation, eos: tuple[int, ...]) -> Writing:
        """The answer, with what this step has written before a stop or before it ran out of memory."""
        if self.writing is None:
            ids, names, known = [], (), SESSION.open
            if any(self.so_far.values()):
                if known is not None and known.keys == talk.keys and known.sent == self.so_far:
                    ids, names = known.ids, known.names
                else:
                    ids, names = again(chat, self.so_far, thinks=talk.thinks)
            self.writing = Writing(chat, self.tools, eos, thinks=talk.thinks, thoughts=self.req.thinking, names=names)
            for token in ids:
                self.writing.take(token)
            if any(self.so_far.values()):
                self.writing.sent = dict(self.so_far)
            self.writing.tell = self.ctx.stream
            _force(self.writing)
        return self.writing

    def _run(self, write: bool, tight: bool) -> dict[str, Any]:
        req, models = self.req, self.ctx.models
        entry = self._model()
        llm: LLM = entry.module
        chat = chat_of(llm.tokenizer, llm.chat_template, llm.info.family)
        vocabulary(llm.tokenizer)  # made once; `prepare` has the time
        talk = self._conversation(chat, bool(req.picture_file) or _sees(llm))
        ids, keys, prompt, left = talk.ids, talk.keys, len(talk.ids), 0
        if write:
            written = self._begin(chat, talk, llm.eos).ids
            ids, keys, left = ids + written, keys + written, max(0, req.new_tokens - len(written))
        else:
            prompt = talk.answer if SESSION.turn else talk.newest
            ids, keys = ids[:prompt], keys[:prompt]
        if talk.pictures:
            llm._encoder.ensure_vision().visual.to("cpu")
        config = llm.model.config
        saved = not {"linear_attention", "sliding_attention"}.isdisjoint(getattr(config, "layer_types", None) or ())
        at = SESSION.place(keys, saved)
        looks = any(p.at + p.tokens > at for p in talk.pictures if p.at < len(ids))
        part = SMALL_PART if tight else PART

        def needs(context: int) -> tuple[int, int]:
            room = min(context, len(ids) + left)
            return room, memory_bytes(config, room) + reading_bytes(config, part, room) + (tower_bytes(llm) if looks else 0)

        experts = routed(llm)
        least = max(1, int(getattr(config, "num_experts_per_tok", 1)))  # a cache of experts holds at least what a token chooses
        contexts = [req.context] if req.context <= SMALL_CONTEXT else [SMALL_CONTEXT] if tight else [req.context, SMALL_CONTEXT]
        context = next((c for c in contexts if not tight and self._fits(entry, needs(c)[1], least if experts else None)), None)
        whole, context = context is not None, context or contexts[-1]
        if len(ids) + min(LEAST_ANSWER, left) > context:
            return self._result("context", context, prompt, kept=0, read=0, streamed=False)
        room, need = needs(context)
        if experts:
            slots = self._slots(entry, experts, need) if whole else least
            for e in experts:
                e.set_slots(slots)
            entry.bytes = held_bytes(llm)
            need += max(e.work_bytes() for e in experts)
        with self._placed(entry, need, whole):
            if experts and whole:
                pinned(experts, self.device_of(llm))
            at = SESSION.place(keys, saved)
            SESSION.cut(at, (talk.start, talk.newest, talk.answer))
            stop, streamed, started = "end", g.is_streamed(llm.model), time.monotonic()
            try:
                reader = _Reader(self.ctx, llm, talk, ids, keys, at, room, part)
                try:
                    logits = reader.read()
                    self.seconds["read"] += time.monotonic() - started
                    if write:
                        stop = self._write(reader, logits)
                except g.Cancelled:
                    reader.close()
                    self._keep(talk)
                    raise
                reader.close()
            except g.Cancelled:
                raise
            except BaseException:
                SESSION.release()  # the layers may remember different tokens now
                raise
        self._keep(talk)
        if write and stop in ("end", "calls"):
            number = sum(m["role"] == "assistant" for m in req.messages[SESSION.turn[0]:]) if SESSION.turn else 0
            SESSION.written = [*SESSION.written[:number], Written(self.writing.message, ids[talk.answer:prompt] + self.writing.ids)]
        return self._result(stop, context, prompt, kept=min(at, prompt), read=prompt - min(at, prompt), streamed=streamed)

    def _keep(self, talk: Conversation) -> None:
        if (w := self.writing) is not None:
            SESSION.open = Open(talk.keys, list(w.ids), dict(w.sent), w.names)

    def _write(self, reader: "_Reader", logits: torch.Tensor) -> str:
        """Token by token, until one of the reasons to stop."""
        writing, started = self.writing, time.monotonic()
        try:
            while len(writing.ids) < self.req.new_tokens:
                token = writing.pick(logits, self.sampling)
                self.seconds["first"] = self.seconds["first"] or time.monotonic() - self.started
                if token in writing.eos:
                    return "calls" if writing.calls else "end"
                before = len(writing.ids)
                writing.take(token)
                _force(writing)
                reader.add(writing.ids[before:])
                if writing.over:
                    return "calls"
                if len(writing.ids) >= self.req.new_tokens or len(reader.ids) > reader.room:
                    break
                logits = reader.read()
            return "length"
        finally:
            self.seconds["write"] += time.monotonic() - started

    def _result(self, stop: str, context: int, prompt: int, *, kept: int, read: int, streamed: bool) -> dict[str, Any]:
        out = {"context": context, "tokens": {"prompt": prompt, "kept": kept, "read": read}, "seconds": {k: round(v, 3) for k, v in self.seconds.items()},
               "streamed": streamed}
        if (w := self.writing) is None:
            return out
        out["tokens"] |= {"written": len(w.ids), "thinking": w.thought}
        return {"message": w.message, "stop": stop, "cut_call": w.cut_call if stop == "length" else None, **out, "searches": w.searches}


def _sees(llm: LLM) -> bool:
    """Whether the model's own file holds the part that looks at pictures (a Qwen VL release says `vision`, Gemma 4 `pictures`)."""
    return bool(getattr(llm.info, "vision", False) or getattr(llm.info, "pictures", False))


def _backend(models: Any) -> Any:
    return models.backend


def _force(writing: Writing) -> None:
    """Take what can only come next."""
    while not writing.over and (tokens := writing.forced()):
        for token in tokens:
            writing.take(token)


class _Reader:
    """The model with its memory on the card. `ids`: the tokens, of which the model has read `used`."""

    def __init__(self, ctx: g.Context, llm: LLM, talk: Conversation, ids: list[int], keys: list[int], at: int, room: int, part: int):
        self.ctx, self.llm, self.ids, self.keys, self.used, self.room, self.part = ctx, llm, list(ids), list(keys), at, room, part
        self.device = g.module_device(llm.model)
        self.prompt = len(talk.ids)
        self.seen: list[tuple[Picture, Any]] = []
        self.positions: torch.Tensor | None = None
        self.whole = [p for p in talk.pictures if getattr(llm.model.config, "use_bidirectional_attention", None) == "vision"]  # the tokens of such a
        # picture look at each other, so they are read in one part
        self.before: Any = None  # the running state before the part that was stopped in the middle
        self.cache = SESSION.to_card(llm.model.config, self.device, room, max([part, *(p.tokens for p in self.whole)]))
        if talk.pictures:
            self._look(talk)

    def add(self, tokens: list[int]) -> None:
        self.ids += tokens
        self.keys += tokens

    def read(self) -> torch.Tensor:
        """Read all that is not read yet, in parts; the scores of the next token."""
        begin, end = self.used, len(self.ids)
        while True:
            self.ctx.check_cancelled()
            stop = min([p for p in SESSION.places if p > self.used] + [self.used + self.part, end])
            for p in self.whole:
                if p.at < stop < p.at + p.tokens:
                    stop = p.at if p.at > self.used else p.at + p.tokens
            out = self._stoppable(stop) if stop - self.used >= LONG else self._forward(self.used, stop)
            self.used = stop
            if stop in SESSION.places:
                SESSION.save(self.cache, stop)
            if end - begin > self.part:
                self.ctx.progress(stop - begin, end - begin, "read")
            if stop < end and self.device.type == "cuda":
                torch.cuda.empty_cache()  # the next part needs larger blocks: those of this one would be held for nothing
            if stop == end:
                return self.llm.lm_head(out.last_hidden_state[:, -1:])[0, -1].float()

    def close(self) -> None:
        SESSION.to_ram(self.cache, self.keys[:self.used], self.before)

    def _stoppable(self, stop: int) -> Any:
        """A part takes up to a second, longer on a small card: it is also left between two layers, as if it had not begun."""
        before = running(self.cache)

        def check(*_: Any) -> None:
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)  # the card is behind with its work
            self.ctx.check_cancelled()

        hooks = [layer.register_forward_pre_hook(check) for layer in self.llm.model.layers]
        try:
            return self._forward(self.used, stop)
        except g.Cancelled:
            self.before = before
            raise
        finally:
            for hook in hooks:
                hook.remove()

    def _forward(self, start: int, stop: int) -> Any:
        ids = torch.tensor([self.ids[start:stop]], device=self.device)
        shown = self._part(start, stop)
        if self.positions is None and not shown:
            return self.llm.model(input_ids=ids, cache=self.cache, use_cache=True)
        if self.positions is None:
            types = torch.zeros(1, stop, dtype=torch.long, device=self.device)
            for p in self.whole:
                types[0, p.at:p.at + p.tokens] = 1
            return self.llm._encoder.vl(input_ids=ids, mm_token_type_ids=types, cache=self.cache, use_cache=True, mm_encoder_outputs=shown)
        behind = torch.arange(max(0, stop - max(start, self.prompt))) + int(self.positions.max()) + 1 + max(0, start - self.prompt)  # what is written
        places = torch.cat([self.positions[:, :, start:stop], behind.expand(3, 1, -1)], dim=-1)
        return self.llm._encoder.vl(input_ids=ids, position_ids=places.to(self.device), cache=self.cache, use_cache=True, mm_encoder_outputs=shown)

    def _look(self, talk: Conversation) -> None:
        """Work out where everything is, and look at the pictures that are not read yet."""
        encoder, family = self.llm._encoder, self.llm.info.family
        if not self.whole:
            types = torch.zeros(1, self.prompt, dtype=torch.long)
            for p in talk.pictures:
                types[0, p.at:p.at + p.tokens] = 1
            self.positions = encoder.vl.get_rope_index(torch.tensor([talk.ids]), types, image_grid_thw=torch.tensor([p.grid for p in talk.pictures]))[0]
        new = [p for p in talk.pictures if self.used < p.at + p.tokens and p.at < len(self.ids)]
        if not new:
            return
        encoder.visual.to(self.device)
        try:
            for n, p in enumerate(new):
                self.ctx.check_cancelled()
                self.ctx.progress(n, len(new), "look")
                inputs = {k: v.to(self.device) for k, v in picture_inputs(family, p.path).items()}
                self.seen.append((p, encoder.vl.get_image_features(**inputs, return_dict=True)))
            self.ctx.progress(len(new), len(new), "look")
        finally:
            encoder.visual.to("cpu")  # the model manager does not count it

    def _part(self, start: int, stop: int) -> dict[str, Any]:
        """What was seen at the tokens from `start` to `stop`, as the model takes it."""
        shown, deep = [], []
        for p, out in self.seen:
            piece = slice(max(start - p.at, 0), max(stop - p.at, 0))
            if piece.start < min(piece.stop, p.tokens):
                shown.append(out.pooler_output[0][piece])
                deep.append([layer[0][piece] for layer in getattr(out, "deepstack_features", None) or ()])
        return {"image": SimpleNamespace(pooler_output=shown, deepstack_features=[list(layer) for layer in zip(*deep)])} if shown else {}
