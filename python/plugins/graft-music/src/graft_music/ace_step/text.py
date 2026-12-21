"""ACE-Step 1.5 text side: the prompt layouts, the Qwen3-Embedding text encoder (caption -> last hidden state; lyrics
-> its token-embedding table) and the 5 Hz language model that plans the metadata and writes 5 Hz audio codes.

Prompt layouts, task instructions, track names and the language-model protocol are ACE-Step's (MIT,
`acestep/constants.py`, `acestep/llm_inference.py`); the decoding loop here is Graft's own (classifier-free guidance
over two cached sequences, audio-code tokens only in the codes phase, the plan phase stopped at `</think>`).
Upstream's grammar-constrained decoding of the plan is not ported: values the user sets replace what the model wrote.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import graft as g
import torch

from graft_core.toolkit.sampling import cfg_mix

TE_LOADER = "graft_music.ace_step_text"
LM_LOADER = "graft_music.ace_step_lm"
CONFIGS = Path(__file__).parent / "configs"

DIT_INSTRUCTION = "Fill the audio semantic mask based on the given conditions:"
LM_INSTRUCTION = "Generate audio semantic tokens based on the given conditions:"
TASK_INSTRUCTIONS = {
    "text2music": DIT_INSTRUCTION,
    "repaint": "Repaint the mask area based on the given conditions:",
    "cover": "Generate audio semantic tokens based on the given conditions:",
    "extract": "Extract the {TRACK_NAME} track from the audio:",
    "extract_default": "Extract the track from the audio:",
    "lego": "Generate the {TRACK_NAME} track based on the audio context:",
    "lego_default": "Generate the track based on the audio context:",
    "complete": "Complete the input track with {TRACK_CLASSES}:",
    "complete_default": "Complete the input track:",
}
TASKS = ["text2music", "cover", "repaint", "lego", "extract", "complete"]
BASE_ONLY = ("lego", "extract", "complete")
TRACK_NAMES = ["woodwinds", "brass", "fx", "synth", "strings", "percussion", "keyboard", "guitar", "bass", "drums",
               "backing_vocals", "vocals"]
LANGUAGES = ["unknown", "ar", "az", "bg", "bn", "ca", "cs", "da", "de", "el", "en", "es", "fa", "fi", "fr", "he", "hi", "hr", "ht",
             "hu", "id", "is", "it", "ja", "ko", "la", "lt", "ms", "ne", "nl", "no", "pa", "pl", "pt", "ro", "ru", "sa", "sk", "sr",
             "sv", "sw", "ta", "te", "th", "tl", "tr", "uk", "ur", "vi", "yue", "zh"]
TIME_SIGNATURES = ["auto", "2", "3", "4", "6"]
BPM_MIN, BPM_MAX, DURATION_MIN, DURATION_MAX = 30, 300, 10, 600
MAX_LYRIC_CHARS = 4096
CODES_PER_SECOND = 5
AUDIO_CODES = 64000  # FSQ levels 8*8*8*5*5*5

SFT_PROMPT = "# Instruction\n{}\n\n# Caption\n{}\n\n# Metas\n{}<|endoftext|>\n"


def instruction(task: str, track: str = "", tracks: list[str] | None = None) -> str:
    if task == "extract":
        return TASK_INSTRUCTIONS["extract"].format(TRACK_NAME=track.upper()) if track else TASK_INSTRUCTIONS["extract_default"]
    if task == "lego":
        return TASK_INSTRUCTIONS["lego"].format(TRACK_NAME=track.upper()) if track else TASK_INSTRUCTIONS["lego_default"]
    if task == "complete":
        if tracks:
            return TASK_INSTRUCTIONS["complete"].format(TRACK_CLASSES=" | ".join(t.upper() for t in tracks))
        return TASK_INSTRUCTIONS["complete_default"]
    return TASK_INSTRUCTIONS.get(task, DIT_INSTRUCTION)


def metas_text(bpm: int | None, keyscale: str, time_signature: str, duration: float | None) -> str:
    """The `# Metas` block: N/A for what is not set (the duration line only when known), as upstream."""
    ts = time_signature if time_signature and time_signature not in ("auto", "N/A") else "N/A"
    out = f"- bpm: {bpm if bpm else 'N/A'}\n- timesignature: {ts}\n- keyscale: {keyscale.strip() or 'N/A'}\n"
    if duration is not None:
        out += f"- duration: {int(duration)} seconds\n"
    return out


def caption_prompt(task_instruction: str, caption: str, metas: str) -> str:
    text = task_instruction if task_instruction.endswith(":") else task_instruction + ":"
    return SFT_PROMPT.format(text, caption, metas)


def lyrics_prompt(lyrics: str, language: str) -> str:
    return f"# Languages\n{language}\n\n# Lyric\n{lyrics}<|endoftext|>"


# ---------------------------------------------------------------------------------------------------- text encoder


class TextEncoder(torch.nn.Module):
    """Qwen3-Embedding-0.6B: `encode` gives the last hidden state of a caption prompt, `embed` the token-embedding
    rows of a lyrics prompt (the lyric encoder in the DiT does the rest)."""

    def __init__(self, model, tokenizer) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer

    def ids(self, text: str, limit: int) -> torch.Tensor:
        return torch.tensor(self.tokenizer.encode(text).ids[:limit], dtype=torch.long)

    @torch.no_grad()
    def encode(self, text: str) -> torch.Tensor:
        ids = self.ids(text, 256).to(self.model.embed_tokens.weight.device)
        return self.model(input_ids=ids[None]).last_hidden_state[0]

    @torch.no_grad()
    def embed(self, text: str) -> torch.Tensor:
        ids = self.ids(text, 2048).to(self.model.embed_tokens.weight.device)
        return self.model.embed_tokens(ids)


def _tokenizer(folder: Path):
    from tokenizers import Tokenizer

    path = folder / "tokenizer.json"
    if not path.is_file():
        raise g.ModelLoadError(f"{folder.name}: no tokenizer.json in the folder")
    return Tokenizer.from_file(str(path))


def _qwen3_config(folder: Path, shapes: dict[str, tuple[int, ...]], fallback: str):
    from transformers import Qwen3Config

    cfg_path = folder / "config.json"
    raw = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else json.loads((CONFIGS / fallback).read_text(encoding="utf-8"))
    vocab = next((s[0] for k, s in shapes.items() if k.endswith("embed_tokens.weight")), raw.get("vocab_size"))
    layers = 1 + max(int(m.group(1)) for k in shapes if (m := re.search(r"layers\.(\d+)\.", k)))
    raw.update(vocab_size=vocab, num_hidden_layers=layers, layer_types=["full_attention"] * layers)
    raw.pop("architectures", None), raw.pop("transformers_version", None)
    return Qwen3Config(**raw)


def _read(folder: Path) -> tuple[dict[str, torch.Tensor], dict[str, tuple[int, ...]]]:
    from graft_core.toolkit.weights import open_state_dict

    files = sorted(folder.glob("*.safetensors"))
    if not files:
        raise g.ModelLoadError(f"{folder.name}: no safetensors weights in the folder")
    state: dict[str, torch.Tensor] = {}
    for f in files:
        state.update(open_state_dict(f))
    return state, {k: tuple(v.shape) for k, v in state.items()}


def _dtype(descriptor: dict[str, Any]) -> torch.dtype:
    # Stays: any other label (also a choice outside the node's list) is bf16, where `torch_dtype` raises.
    return {"fp32": torch.float32, "fp16": torch.float16}.get(str(descriptor.get("dtype")), torch.bfloat16)


@g.model_loader(TE_LOADER)
def load_text_encoder(descriptor: dict[str, Any]) -> TextEncoder:
    """A Qwen3-Embedding folder (weights and tokenizer.json; the config falls back to the published one)."""
    from graft_core.toolkit.attention import hf_impl
    from transformers import Qwen3Model

    from graft_core.toolkit.text import encoder_kind, encoder_refused

    folder = Path(descriptor["path"])
    first = next(iter(sorted(folder.glob("*.safetensors"))), folder)
    kind = encoder_kind(first)
    if first != folder and (kind is None or not kind.id.startswith("qwen3_")):
        raise encoder_refused(folder.name, first, "ACE-Step 1.5 needs the Qwen3-Embedding-0.6B folder here", kind)
    state, shapes = _read(folder)
    state = {k.removeprefix("model."): v for k, v in state.items()}
    cfg = _qwen3_config(folder, shapes, "qwen3_embedding_0.6b.json")
    cfg._attn_implementation = hf_impl()
    with torch.device("meta"):
        model = Qwen3Model(cfg)
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise g.ModelLoadError(f"{folder.name}: not a Qwen3 text encoder ({len(missing)} missing, {len(unexpected)} unexpected tensors)")
    model.rotary_emb = type(model.rotary_emb)(config=cfg)  # its buffers were made on the meta device
    return TextEncoder(model.to(_dtype(descriptor)).eval().requires_grad_(False), _tokenizer(folder))


# ---------------------------------------------------------------------------------------------------- language model


class Planner(torch.nn.Module):
    """The 5 Hz language model (a Qwen3 causal LM whose vocabulary adds 65,535 `<|audio_code_N|>` tokens)."""

    def __init__(self, model, tokenizer) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        first = tokenizer.token_to_id("<|audio_code_0|>")
        if first is None:
            raise g.ModelLoadError("this language model's tokenizer has no audio-code tokens (not an ACE-Step 5 Hz LM)")
        self.code0 = first
        self.think_end = tokenizer.token_to_id("</think>")
        self.im_end = tokenizer.token_to_id("<|im_end|>")
        self.eos = tokenizer.token_to_id("<|endoftext|>")


@g.model_loader(LM_LOADER)
def load_planner(descriptor: dict[str, Any]) -> Planner:
    from graft_core.toolkit.attention import hf_impl
    from transformers import Qwen3ForCausalLM

    folder = Path(descriptor["path"])
    state, shapes = _read(folder)
    cfg = _qwen3_config(folder, shapes, "acestep_5hz_lm_0.6b.json")
    cfg._attn_implementation = hf_impl()
    with torch.device("meta"):
        model = Qwen3ForCausalLM(cfg)
    if "lm_head.weight" not in state and cfg.tie_word_embeddings:
        state["lm_head.weight"] = state["model.embed_tokens.weight"]
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    if missing or unexpected:
        raise g.ModelLoadError(f"{folder.name}: not a Qwen3 causal LM ({len(missing)} missing, {len(unexpected)} unexpected tensors)")
    model.model.rotary_emb = type(model.model.rotary_emb)(config=cfg)
    return Planner(model.to(_dtype(descriptor)).eval().requires_grad_(False), _tokenizer(folder))


def chat(user: str) -> str:
    """Qwen chat layout of upstream's two messages, with the assistant turn opened."""
    return (f"<|im_start|>system\n# Instruction\n{LM_INSTRUCTION}\n\n<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")


def plan_prompt(caption: str, lyrics: str) -> str:
    return chat(f"# Caption\n{caption}\n\n# Lyric\n{lyrics}\n")


def cot_text(meta: dict[str, Any]) -> str:
    """The plan as the model was trained to see it: sorted YAML keys inside `<think>` (bpm, caption, duration,
    keyscale, language, timesignature)."""
    import yaml

    items = {}
    for key in ("bpm", "caption", "duration", "keyscale", "language", "timesignature"):
        v = meta.get(key)
        if v is None or v == "":
            continue
        if key == "timesignature" and isinstance(v, str) and v.endswith("/4"):
            v = v.split("/")[0]
        if isinstance(v, str) and v.isdigit():
            v = int(v)
        if isinstance(v, float) and v.is_integer():
            v = int(v)
        items[key] = v
    body = yaml.dump(items, allow_unicode=True, sort_keys=True).strip() if items else ""
    return f"<think>\n{body}\n</think>"


def parse_plan(text: str) -> dict[str, Any]:
    """Fields of a `<think>` block (YAML-like, multi-line values indented), as upstream's parser."""
    m = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    body = (m.group(1) if m else text.split("<|audio_code_")[0]).strip()
    out: dict[str, Any] = {}
    key, lines = None, []

    def flush():
        if key and lines:
            value = "\n".join(lines).strip()
            if key in ("bpm", "duration"):
                try:
                    out[key] = int(float(value))
                except ValueError:
                    out[key] = value
            elif key == "caption":
                out[key] = " ".join(x.strip() for x in value.splitlines() if x.strip())
            elif key in ("genres", "keyscale", "language", "timesignature"):
                out[key] = value
    for line in body.split("\n"):
        if line.strip().startswith("<"):
            continue
        if line and not line[0].isspace() and ":" in line:
            flush()
            k, v = line.split(":", 1)
            key, lines = k.strip().lower(), ([v] if v.strip() else [])
        elif line[:1] in (" ", "\t") and key:
            lines.append(line)
    flush()
    return out


def _filter(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    if top_k and top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.shape[-1])).values[..., -1, None]
        logits = logits.masked_fill(logits < kth, float("-inf"))
    if 0 < top_p < 1.0:
        sorted_logits, idx = torch.sort(logits, descending=True)
        probs = torch.softmax(sorted_logits, dim=-1)
        drop = probs.cumsum(-1) - probs > top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, idx, sorted_logits)
    return logits


class _Seq:
    """One prompt with its KV cache."""

    def __init__(self, model, ids: torch.Tensor) -> None:
        self.model, self.past = model, None
        self.next = ids[None]

    def logits(self) -> torch.Tensor:
        out = self.model(input_ids=self.next, past_key_values=self.past, use_cache=True)
        self.past = out.past_key_values
        return out.logits[0, -1].float()

    def push(self, token: int) -> None:
        self.next = torch.tensor([[token]], device=self.next.device)


@torch.no_grad()
def generate(planner: Planner, prompt: str, *, max_tokens: int, temperature: float, top_k: int, top_p: float, seed: int,
             cfg: float = 1.0, negative: str | None = None, codes_only: bool = False, exact: int = 0, stop: tuple[int, ...] = (),
             check=None, progress=None) -> list[int]:
    """Sample up to `max_tokens` tokens after `prompt`. `codes_only`: only audio-code tokens may be sampled and
    exactly `exact` of them are written. `cfg` > 1 runs the `negative` prompt alongside and mixes the logits
    (uncond + cfg * (cond - uncond)). Plan phase: audio codes are banned and `stop` tokens end it."""
    dev = planner.model.get_input_embeddings().weight.device
    tok = planner.tokenizer
    cond = _Seq(planner.model, torch.tensor(tok.encode(prompt).ids, device=dev))
    uncond = _Seq(planner.model, torch.tensor(tok.encode(negative).ids, device=dev)) if cfg > 1.0 and negative is not None else None
    gen = torch.Generator(device=dev).manual_seed(int(seed) & 0xFFFFFFFFFFFF)
    vocab = planner.model.get_output_embeddings().weight.shape[0]
    lo, hi = planner.code0, min(planner.code0 + AUDIO_CODES, vocab)
    allowed = torch.zeros(vocab, dtype=torch.bool, device=dev)
    if codes_only:
        allowed[lo:hi] = True
    else:
        allowed[:] = True
        allowed[planner.code0:] = False
        allowed[[t for t in (planner.think_end, planner.im_end, planner.eos) if t is not None]] = True
    out: list[int] = []
    total = exact if codes_only else max_tokens
    for step in range(total):
        logits = cond.logits()
        if uncond is not None:
            u = uncond.logits()
            logits = cfg_mix(logits, u, cfg)
        logits = logits.masked_fill(~allowed, float("-inf"))
        if temperature <= 0:
            token = int(torch.argmax(logits))
        else:
            probs = torch.softmax(_filter(logits / temperature, top_k, top_p), dim=-1)
            token = int(torch.multinomial(probs, 1, generator=gen))
        out.append(token)
        if not codes_only and token in stop:
            break
        cond.push(token)
        if uncond is not None:
            uncond.push(token)
        if check is not None:
            check()
        if progress is not None:
            progress(step + 1, total)
    return out


def codes_to_string(codes: list[int]) -> str:
    return "".join(f"<|audio_code_{c}|>" for c in codes)


def parse_codes(text: str) -> list[int]:
    return [max(0, min(int(x), AUDIO_CODES - 1)) for x in re.findall(r"<\|audio_code_(\d+)\|>", text or "")]
