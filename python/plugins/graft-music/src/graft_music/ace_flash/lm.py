"""The ACE Music V1 Flash language model: Qwen3.5-2B with its 24 layers run as a looped transformer (8 prelude layers,
the 8 core layers 1-3 times with a learned orthogonal injection before each core visit, 8 coda layers; every visit
keeps its own cache slot), and the three stages it writes: a YAML plan, an optional ABC score, then 25 music tokens
per second.

Ported from ACE-Music/ACE-Music-V1-Flash (Apache-2.0): `acemusic/backend/pytorch/lm_transformers.py` (the looped model on
transformers' Qwen3.5 classes, the window repetition penalty, top-k with ties by id then top-p), `loop_boundary.py`,
`acemusic/lm/loop_config.py`, `acemusic/lm/stages.py` (the stage protocol). Graft samples each token on the CPU generator
from the kept top-k/top-p set (the same choice on any GPU); the stage vocabulary restriction is applied by scoring only
the allowed rows of the tied output head (the music stage reads 32,770 of 280,845 rows).
DSpark speculative drafting is not ported (optional upstream on NVIDIA; the result distribution is the same).
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator

import torch
from torch import nn

from graft_music.ace_flash import contract as C

PREFIX = tuple(range(0, 8))
CORE = tuple(range(8, 16))
SUFFIX = tuple(range(16, 24))
CONTEXT = 24576
DEPTHS = (1, 2, 3)


def logical_layout(depth: int) -> tuple[int, ...]:
    return (*PREFIX, *(CORE * depth), *SUFFIX)


def inject(state, decay, write, epsilon):
    """The loop boundary: decay the state, remove its component along the first write (orthogonal injection), add it."""
    retained = state * decay
    if epsilon is not None:
        value, anchor = retained.float(), write.float()
        coef = (value * anchor).sum(dim=-1, keepdim=True) / (anchor.square().sum(dim=-1, keepdim=True) + epsilon)
        retained = (value - coef * anchor).to(retained.dtype)
    return retained + write


class LoopInjection(nn.Module):
    def __init__(self, width: int, context: int, epsilon: float | None):
        super().__init__()
        self.ortho_eps = epsilon
        self.register_buffer("projection", torch.eye(width))
        self.register_buffer("scale", torch.ones(width))
        self.register_buffer("decay", torch.full((width,), math.exp(-1.0)))
        # The release has no table: the reference draws it from CPU seed 42, the same in every runtime.
        gen = torch.Generator(device="cpu").manual_seed(42)
        self.register_buffer("initial_state", torch.randn(context, width, generator=gen) / math.sqrt(width))
        self.write = None

    def load(self, saved: dict[str, torch.Tensor]) -> None:
        if set(saved) != {"projection.weight", "log_a", "dt_bias"}:
            raise ValueError(f"unexpected loop injection tensors {sorted(saved)}")
        step = torch.nn.functional.softplus(saved["dt_bias"].float())
        self.projection = saved["projection.weight"].contiguous()
        self.scale = step
        self.decay = torch.exp(-step * saved["log_a"].float().exp())


class Boundary(nn.Module):
    """The first layer of a core visit with the loop boundary in front of it."""

    def __init__(self, layer: nn.Module, loop: LoopInjection, *, first: bool):
        super().__init__()
        self.layer = layer
        self.loop = loop
        self.first = first

    def forward(self, hidden_states, position_embeddings=None, attention_mask=None, position_ids=None, **kwargs):
        loop = self.loop
        dt = hidden_states.dtype
        if self.first:
            loop.write = (hidden_states @ loop.projection.to(dt).T) * loop.scale.to(dt)
            length = hidden_states.shape[1]
            start = int(position_ids[0, 0]) if position_ids is not None else 0
            state = loop.initial_state[start: start + length].to(dt)
        else:
            state = hidden_states
        hidden = inject(state, loop.decay.to(dt), loop.write, loop.ortho_eps)
        return self.layer(hidden, position_embeddings=position_embeddings, attention_mask=attention_mask,
                          position_ids=position_ids, **kwargs)


def text_options(config: dict[str, Any]) -> dict[str, Any]:
    return dict(config.get("text_config") or config)


def build(config: dict[str, Any], depth: int, *, epsilon: float | None, context: int = CONTEXT):
    """The looped Qwen3_5ForCausalLM on the meta device (layers not yet aliased) and its config."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    if depth not in DEPTHS:
        raise ValueError("loop depth must be 1, 2 or 3")
    options = text_options(config)
    types = options["layer_types"]
    if len(types) != 24:
        raise ValueError(f"the Flash loop needs the 24-layer Qwen3.5-2B, not {len(types)} layers")
    layout = logical_layout(depth)
    options["layer_types"] = [types[i] for i in layout]
    options["num_hidden_layers"] = len(layout)
    options.pop("dtype", None)
    cfg = Qwen3_5TextConfig(**options)
    cfg._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    model.loop_layout = layout
    model.loop_epsilon = epsilon
    return model, cfg


def map_key(name: str, canonical: dict[int, int]) -> str | None:
    """A release key -> the looped model's key (None: not used, e.g. the multi-token-prediction head)."""
    if name.startswith(("model.visual.", "mtp.")):
        return None
    prefix = "model.language_model."
    if not name.startswith(prefix):
        raise ValueError(f"unexpected language-model tensor {name}")
    rest = name[len(prefix):]
    m = re.match(r"layers\.(\d+)\.(.+)$", rest)
    return f"model.layers.{canonical[int(m[1])]}.{m[2]}" if m else f"model.{rest}"


_SHARED = ("Linear", "QuantLinear", "Conv1d", "Qwen3_5RMSNorm", "Qwen3_5RMSNormGated")


def finish(model, cfg, state: dict[str, Any], loop_state: dict[str, torch.Tensor] | None, *, dtype: torch.dtype,
           context: int = CONTEXT):
    """Assign the canonical layers' weights, alias the repeated core visits, tie the head and wrap the core entries."""
    from graft_core.components.quant.compressed import hold_quantized

    layout = model.loop_layout
    canonical = {p: layout.index(p) for p in layout}
    hold_quantized(model, state, dtype)
    state = {k: (v.to(dtype) if isinstance(v, torch.Tensor) and v.is_floating_point() and v.dtype != torch.float8_e4m3fn else v)
             for k, v in state.items()}
    result = model.load_state_dict(state, strict=False, assign=True)
    if result.unexpected_keys:
        raise ValueError(f"tensors that are not Qwen3.5: {sorted(result.unexpected_keys)[:4]}")
    layers = model.model.layers
    for logical, physical in enumerate(layout):
        first = canonical[physical]
        if logical == first:
            continue
        src, dst = layers[first], layers[logical]
        done: list[str] = []
        for name, mod in src.named_modules():
            if not name or any(name.startswith(d + ".") for d in done):
                continue
            if type(mod).__name__ in _SHARED:
                dst.set_submodule(name, mod)
                done.append(name)
        for name, p in src.named_parameters():
            owner, _, leaf = name.rpartition(".")
            if any(name.startswith(d + ".") for d in done):
                continue
            dst.get_submodule(owner).register_parameter(leaf, p)
    model.lm_head.weight = model.model.embed_tokens.weight
    with torch.device("cpu"):
        model.model.rotary_emb = type(model.model.rotary_emb)(cfg)
        loop = LoopInjection(cfg.hidden_size, context, model.loop_epsilon)
    if loop_state is not None:
        loop.load(loop_state)
    loop.to(dtype)
    model.model.layers = nn.ModuleList(
        Boundary(layers[i], loop, first=i == canonical[CORE[0]]) if p == CORE[0] else layers[i] for i, p in enumerate(layout))
    model.loop_injection = loop
    stray = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
    if stray:
        raise ValueError(f"tensors the files do not provide: {stray[:4]}")
    return model.eval().requires_grad_(False)


# ---------------------------------------------------------------------------------------------- sampling


def penalize(logits: torch.Tensor, history: list[int], positions: Callable[[int], int | None], penalty: float, window: int):
    """The Flash window repetition penalty: a token among the last `window` of the stage's own tokens has its logit
    multiplied (negative) or divided (positive) by `penalty` once per occurrence."""
    if not window or penalty == 1 or not history:
        return logits
    counts: dict[int, int] = {}
    for t in history[-window:]:
        p = positions(t)
        if p is not None:
            counts[p] = counts.get(p, 0) + 1
    if not counts:
        return logits
    rows = torch.tensor(list(counts), dtype=torch.long, device=logits.device)
    factor = torch.tensor([float(penalty) ** c for c in counts.values()], dtype=torch.float32, device=logits.device)
    out = logits.float()
    values = out[rows]
    return out.index_put((rows,), torch.where(values < 0, values * factor, values / factor))


def pick(logits: torch.Tensor, recipe: dict[str, Any], generator: torch.Generator) -> int:
    """Temperature, softmax, top-k (ties kept by lowest index), top-p over the whole mass, then one draw on the CPU."""
    logits = logits.float() / max(float(recipe["temperature"]), 1e-5)
    probs = torch.softmax(logits, dim=-1)
    size = probs.numel()
    top_k = int(recipe.get("top_k") or 0)
    top_p = float(recipe.get("top_p") or 1.0)
    limit = min(top_k, size) if top_k > 0 else size
    values, indices = torch.sort(probs, descending=True, stable=True)
    values, indices = values[:limit], indices[:limit]
    if top_p < 1.0:
        before = torch.cumsum(values, 0) - values
        keep = before < top_p
        keep[0] = True
        values = values * keep
    kept = (values / values.sum()).cpu()
    choice = int(torch.multinomial(kept, 1, generator=generator).item())
    return int(indices[choice].item())


# ---------------------------------------------------------------------------------------------- the stages


@dataclass
class Request:
    caption: str
    lyrics: str
    seed: int
    abc: bool = True
    music: bool = True
    score: str = ""
    duration: float | None = None
    max_duration: float = C.MAX_DURATION_SECONDS
    bpm: float | None = None
    keyscale: str | None = None
    timesignature: str | None = None
    sampling: dict[str, dict[str, Any]] = field(default_factory=lambda: {k: dict(v) for k, v in C.SAMPLING_DEFAULTS.items()})


@dataclass
class Song:
    """What the language model wrote: the plan, its metadata, the DiT condition, the score and the music tokens."""

    plan: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    condition: dict[str, Any] = field(default_factory=dict)
    abc: str = ""
    music_tokens: list[int] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class FlashLM(nn.Module):
    """The looped model, its tokenizer (`tokenizers.Tokenizer`) and the stage token sets."""

    def __init__(self, model: nn.Module, cfg: Any, tokenizer: Any, depth: int, precision: str):
        super().__init__()
        self.model = model
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.depth = depth
        self.precision = precision
        tid = tokenizer.token_to_id
        first, last = tid("<|00000|>"), tid("<|32767|>")
        if first is None or last is None or last - first + 1 != C.MUSIC_TOKEN_VOCAB:
            raise ValueError("the tokenizer has no contiguous <|00000|>..<|32767|> music tokens")
        self.first, self.last = int(first), int(last)
        self.think_id = tid("</think>")
        self.text_limit = tid("<|endoftext|>")
        if self.think_id is None or self.text_limit is None:
            raise ValueError("the tokenizer lacks </think> or <|endoftext|>")
        self.stops = frozenset(int(t) for t in (tid("<|endoftext|>"), tid("<|im_end|>")) if t is not None)
        self.cot_stops = self.stops | {int(self.think_id)}

    @property
    def device(self) -> torch.device:
        return self.model.model.embed_tokens.weight.device

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    # ------------------------------------------------------------------ one stage

    def _head(self, stage: str):
        """(score function: hidden [H] -> logits over the stage's rows, row -> token id, token id -> row)."""
        table = self.model.model.embed_tokens.weight
        if stage == "music":
            stops = sorted(self.stops)
            rows = torch.cat([torch.arange(self.first, self.last + 1), torch.tensor(stops, dtype=torch.long)]).to(table.device)
            sub = table[rows]
            n = self.last - self.first + 1
            stop_rows = {t: n + i for i, t in enumerate(stops)}

            def to_row(t: int) -> int | None:
                return t - self.first if self.first <= t <= self.last else stop_rows.get(t)

            return (lambda h: sub @ h.to(sub.dtype)), (lambda r: int(rows[r])), to_row
        if stage == "abc":
            sub = table[: self.text_limit]
            return (lambda h: sub @ h.to(sub.dtype)), (lambda r: r), (lambda t: t if t < self.text_limit else None)
        mask = torch.zeros(table.shape[0], dtype=torch.bool, device=table.device)
        mask[self.first: self.last + 1] = True

        def score(h):
            return (table @ h.to(table.dtype)).float().masked_fill(mask, float("-inf"))

        return score, (lambda r: r), (lambda t: t)

    def sample(self, stage: str, prefix: list[int], ids: list[int], *, seed: int, limit: int, recipe: dict[str, Any],
               check: Callable[[], None] | None = None) -> Iterator[tuple[str, int | None]]:
        """Prefill `prefix + ids` once, then decode one token at a time; yields ("token", id) per token and finally
        ("stop", token) or ("length", None). Appends to `ids`."""
        from transformers import DynamicCache

        tokens = prefix + ids
        remaining = min(limit - len(ids), CONTEXT - len(tokens))
        if remaining <= 0:
            yield "length", None
            return
        score, row_id, to_row = self._head(stage)
        history = list(ids)
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        cache = DynamicCache(config=self.cfg)
        dev = self.device
        inner = self.model.model
        hidden = inner(input_ids=torch.tensor([tokens], dtype=torch.long, device=dev), cache=cache, use_cache=True).last_hidden_state
        tail = ""
        for index in range(remaining):
            if check is not None:
                check()
            logits = score(hidden[0, -1])
            logits = penalize(logits, history, to_row, recipe["penalty"], recipe["window"])
            token = row_id(pick(logits, recipe, gen))
            history.append(token)
            ids.append(token)
            yield "token", token
            if stage == "music":
                if token in self.stops:
                    yield "stop", token
                    return
            else:
                if stage == "abc":
                    tail = self.decode(ids[-12:])
                    if "</abc>" in tail:
                        yield "stop", -1
                        return
                if token in self.cot_stops:
                    yield "stop", token
                    return
            if index + 1 < remaining:
                hidden = inner(input_ids=torch.tensor([[token]], dtype=torch.long, device=dev), cache=cache,
                               use_cache=True).last_hidden_state
        yield "length", None

    # ------------------------------------------------------------------ the whole song

    def stages(self, req: Request, song: Song, *, check: Callable[[], None] | None = None,
               log: Callable[[str], None] | None = None) -> Iterator[tuple[str, Any]]:
        """Run plan, optional ABC and music; yields ("plan", song), ("abc", song) and ("music", token) as they are made."""
        log = log or (lambda m: None)
        user, chat = C.chat_for(req.caption, req.lyrics, req.abc or bool(req.score))
        maximum = min(float(req.max_duration or C.MAX_DURATION_SECONDS), C.MAX_DURATION_SECONDS)
        music_limit = C.code_budget(min(req.duration, maximum) if req.duration else maximum)
        given: dict[str, str] = {}
        for key, value in (("bpm", req.bpm), ("keyscale", req.keyscale), ("timesignature", req.timesignature)):
            if value not in (None, ""):
                given[key] = str(int(value) if isinstance(value, float) and value.is_integer() else value)
        if req.duration:
            given["duration"] = format(min(req.duration, maximum), ".15g")
        stage, prefix, ids, attempt, forcings = "plan", self.encode(chat), [], 0, 0
        sampling = req.sampling
        while True:
            if stage == "plan" and not ids and "bpm" in given:
                ids = self.encode(f"<think>\nbpm: {given['bpm']}\n")
            limit = {"plan": C.STAGE_LIMITS["plan"], "abc": C.STAGE_LIMITS["abc"], "music": music_limit}[stage]
            seed = req.seed + attempt * C.COT_RETRY_SEED_STRIDE if stage == "plan" else req.seed + int(stage == "music")
            reason, stop = "length", None
            for kind, value in self.sample(stage, prefix, ids, seed=seed, limit=limit, recipe=sampling[stage], check=check):
                if kind == "token":
                    if stage == "music" and self.first <= value <= self.last:
                        song.music_tokens.append(value - self.first)
                        yield "music", value - self.first
                else:
                    reason, stop = kind, value
            if stage == "plan":
                if stop == self.think_id and (not ids or ids[-1] != self.think_id):
                    ids.append(self.think_id)
                try:
                    plan, complete = C.extract_cot(self.decode(ids))
                    if not complete:
                        raise ValueError("the language model did not close the plan")
                    forced = C.given_plan_prefix(plan, given)
                    if forced is not None:
                        forcings += 1
                        if forcings > 4 * len(C.PLAN_FIELDS):
                            raise ValueError("the plan does not keep the given fields")
                        ids = self.encode(forced)
                        continue
                    meta = C.parse_cot_metadata(plan)
                    duration = C.plan_duration(meta) if "duration" in given else C.automatic_duration(meta)
                except (ValueError, TypeError) as err:
                    attempt += 1
                    log(f"plan attempt {attempt} rejected: {err}")
                    if attempt >= 5:
                        raise
                    ids, forcings = [], 0
                    continue
                duration = min(duration, maximum)
                if duration != C.plan_duration(meta):
                    plan = C.replace_cot_field(plan, "duration", format(duration, ".15g"))
                    meta = C.parse_cot_metadata(plan)
                song.plan, song.metadata = plan, meta
                song.condition = {"caption": meta.get("caption") or req.caption, "lyrics": req.lyrics, "duration_seconds": duration,
                                  "bpm": meta.get("bpm"), "timesignature": meta.get("timesignature"),
                                  "keyscale": meta.get("keyscale"), "vocal_language": meta.get("language")}
                yield "plan", song
                if not (req.abc or req.music or req.score):
                    return
                if req.score:
                    score = req.score + "\n</abc>"
                    song.abc = req.score + "\n"
                    yield "abc", song
                    if not req.music:
                        return
                    stage, prefix, ids = "music", self.encode(chat + plan + "\n<abc>\n" + score + "\n\n"), []
                    continue
                stage = "abc" if req.abc else "music"
                prefix, ids = self.encode(chat + plan + ("\n<abc>\n" if req.abc else "\n\n")), []
            elif stage == "abc":
                score = self.decode(ids)
                if stop == -1 and "</abc>" in score:
                    score = score[: score.index("</abc>") + len("</abc>")]
                if not score.endswith("</abc>"):
                    complete = C.completed_abc_prefix(score)
                    song.warnings.append("the score was not closed; complete bars were kept" if complete
                                         else "the score has no complete bar")
                    if not complete:
                        if not req.music:
                            raise ValueError("the score has no playable bar")
                        without = C.build_chat_prompt(user + "\n\n# Reference\nnone\nuse_abc: false")
                        stage, prefix, ids = "music", self.encode(without + song.plan + "\n\n"), []
                        continue
                    score = complete + "\n</abc>"
                song.abc = score.removesuffix("</abc>")
                yield "abc", song
                if not req.music:
                    return
                stage, prefix, ids = "music", self.encode(chat + song.plan + "\n<abc>\n" + score + "\n\n"), []
            else:
                if not song.music_tokens:
                    raise ValueError("the language model wrote no music tokens")
                return


def read_config(folder: Path) -> dict[str, Any]:
    path = folder / "config.json"
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return json.loads((Path(__file__).parent / "configs" / "lm.json").read_text(encoding="utf-8"))


def loop_epsilon(folder: Path) -> float | None:
    path = folder / "loop" / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"injection": "orthoinj", "ortho_eps": 1e-6}
    if cfg.get("injection") != "orthoinj":
        return None
    eps = float(cfg["ortho_eps"])
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("the loop config needs a positive ortho_eps")
    return eps
