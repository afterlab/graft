"""A tiny Qwen3.5 and a tiny Gemma 4 as the GGUF files llama.cpp's converter makes of them: random weights, the converter's names and value transforms,
and the types a Q4_K_M file mixes. For tests of the language model runtime on the CPU.

Gemma's file has a small vocabulary of its own with the marks of the real one, and the release's chat template (`gemma4_chat_template.jinja`, as in
the header of google/gemma-4-12B-it-qat-q4_0-gguf, Apache-2.0)."""

from __future__ import annotations

from pathlib import Path

import gguf
import numpy as np
import torch

TEMPLATE = "{% for m in messages %}[{{ m.role }}] {{ m.content }}\n{% endfor %}{% if add_generation_prompt %}[assistant] {% endif %}"
KEY_HEADS, VALUE_HEADS, VALUE_WIDTH = 2, 4, 64


def tiny_qwen35(seed: int = 0) -> torch.nn.Module:
    """Three linear-attention layers and a full one, hidden size 64, twice as many value heads as key heads (as the 4B and 9B have)."""
    from transformers import Qwen3_5TextModel

    from graft_core_dev import text_check

    config = text_check.tiny_config("qwen3_5")
    config.linear_num_key_heads, config.linear_num_value_heads, config.linear_value_head_dim = KEY_HEADS, VALUE_HEADS, VALUE_WIDTH
    return text_check.fill_tiny(Qwen3_5TextModel(config), seed)


def q4_k(w: np.ndarray) -> np.ndarray:
    """`[N, 256 * b]` floats as Q4_K blocks: plain minimum and maximum of every group of 32, no search for better scales."""
    n = w.shape[0]
    g = w.reshape(-1, 8, 32).astype(np.float32)
    low = np.maximum(-g.min(-1), 0)
    scale = (g.max(-1) + low) / 15
    d, dmin = (np.maximum(v.max(-1, keepdims=True) / 63, 1e-8).astype(np.float16) for v in (scale, low))
    sc, m = (np.clip(np.round(v / u.astype(np.float32)), 0, 63).astype(np.uint8) for v, u in ((scale, d), (low, dmin)))
    step = np.maximum(d.astype(np.float32) * sc, 1e-12)[..., None]
    q = np.clip(np.round((g + (dmin.astype(np.float32) * m)[..., None]) / step), 0, 15).astype(np.uint8).reshape(-1, 4, 2, 32)
    packed = np.concatenate([sc[:, :4] | (sc[:, 4:] >> 4) << 6, m[:, :4] | (m[:, 4:] >> 4) << 6, (sc[:, 4:] & 15) | (m[:, 4:] & 15) << 4], axis=1)
    blocks = np.concatenate([d.view(np.uint8), dmin.view(np.uint8), packed, (q[:, :, 0] | q[:, :, 1] << 4).reshape(-1, 128)], axis=1)
    return blocks.reshape(n, -1)


def _as(w: np.ndarray, kind: str) -> tuple[np.ndarray, gguf.GGMLQuantizationType]:
    t = gguf.GGMLQuantizationType[kind]
    return (q4_k(w) if kind == "Q4_K" else gguf.quants.quantize(w, t)), t


def write_gguf(path: Path, model: torch.nn.Module, *, tied: bool = True, predict: bool = False, template: str | None = TEMPLATE) -> Path:
    """The model as `path`. `tied`: no output layer in the file. `template`: its chat template. `predict`: with a multi-token-prediction block that the block count
    includes, as Qwen3.8 files have."""
    from graft_core.text.gguf import vhead_index
    from graft_core.text.gguf.maps import DECODER, QWEN35

    names = {v: k for k, v in {**DECODER, **QWEN35}.items()}
    c = model.config
    qk, per = 2 * c.linear_num_key_heads * c.linear_key_head_dim, c.linear_num_value_heads // c.linear_num_key_heads

    def tiled(t: torch.Tensor, start: int, width: int, dim: int = 0) -> torch.Tensor:  # heads grouped by key head -> llama.cpp's order
        return t.index_select(dim, torch.argsort(vhead_index(t.shape[dim], start, c.linear_num_key_heads, per, width)))

    w = gguf.GGUFWriter(str(path), arch="qwen35")
    w.add_name("tiny")
    w.add_block_count(c.num_hidden_layers + int(predict))
    w.add_uint32("qwen35.ssm.state_size", c.linear_key_head_dim)
    w.add_uint32("qwen35.ssm.group_count", c.linear_num_key_heads)
    w.add_uint32("qwen35.ssm.time_step_rank", c.linear_num_value_heads)
    w.add_uint32("qwen35.ssm.inner_size", c.linear_num_value_heads * c.linear_value_head_dim)
    if template is not None:
        w.add_chat_template(template)

    def add(name: str, t: torch.Tensor, kind: str | None = None) -> None:
        arr = np.ascontiguousarray(t.float().numpy())
        data, raw = (arr, None) if kind is None else _as(arr, kind)
        w.add_tensor(name, data, raw_dtype=raw)

    for key, t in model.state_dict().items():
        t = t.detach().float()
        if key == "embed_tokens.weight":
            add("token_embd.weight", t, "Q8_0")
            if not tied:
                add("output.weight", t.flip(0), "Q4_0")
            continue
        if key == "norm.weight":
            add("output_norm.weight", t + 1)
            continue
        _, i, rest = key.split(".", 2)
        block = f"blk.{i}."
        if rest == "linear_attn.A_log":
            add(block + "ssm_a", -torch.exp(tiled(t, 0, 1)))
        elif rest == "linear_attn.dt_bias":
            add(block + "ssm_dt.bias", tiled(t, 0, 1))
        else:
            base, _, suffix = rest.rpartition(".")
            name = names[base]
            if name == "ssm_conv1d":
                t = tiled(t, qk, c.linear_value_head_dim).squeeze(1)
            elif name == "attn_qkv":
                t = tiled(t, qk, c.linear_value_head_dim)
            elif name == "attn_gate":
                t = tiled(t, 0, c.linear_value_head_dim)
            elif name in ("ssm_alpha", "ssm_beta"):
                t = tiled(t, 0, 1)
            elif name == "ssm_out":
                t = tiled(t, 0, c.linear_value_head_dim, 1)
            elif "norm" in name and name != "ssm_norm":
                t = t + 1
            kind = {"ssm_out": "Q4_K", "ffn_down": "Q8_0", "ffn_up": "Q4_1", "ssm_alpha": "Q8_0", "ssm_beta": "Q8_0"}.get(name, "Q4_0")
            add(f"{block}{name}.{suffix}", t, kind if t.ndim == 2 and name != "ssm_conv1d" else None)
    if predict:
        n = c.num_hidden_layers
        add(f"blk.{n}.nextn.eh_proj.weight", torch.zeros(c.hidden_size, 2 * c.hidden_size), "Q4_0")
        add(f"blk.{n}.attn_norm.weight", torch.ones(c.hidden_size))
        add(f"blk.{n}.attn_q.weight", torch.zeros(c.hidden_size, c.hidden_size), "Q4_0")
    return _close(w, path)


MARKS = {"<pad>": 3, "<eos>": 3, "<bos>": 3, "<unk>": 3, "<mask>": 3, "<|tool>": 3, "<tool|>": 3, "<|tool_call>": 4, "<tool_call|>": 4, "<|tool_response>": 4,
         "<tool_response|>": 4, '<|"|>': 4, "<|think|>": 3, "<|channel>": 4, "<channel|>": 4, "<|turn>": 3, "<turn|>": 3, "<|image>": 3, "<|audio>": 3, "<|image|>": 3,
         "<|audio|>": 3, "<image|>": 3, "<audio|>": 3, "<|video|>": 3}  # with their token types: 3 control, 4 defined by the user
WORDS = ("call", "thought", "model", "user", "system", "run", "true", "false", "count", "wait", "mode", "response", "value", "fox", "snow", "word")
SPACE = "\N{LOWER ONE EIGHTH BLOCK}"


def gemma_vocabulary() -> tuple[list[str], list[int], list[str]]:
    """Tokens, their types and the merges: the marks, unused rows, the 256 bytes, what a keyboard writes, runs of line ends, and a few words."""
    tokens, kinds = list(MARKS), list(MARKS.values())
    tokens += ["<unused0>", "<unused1>", *(f"<0x{b:02X}>" for b in range(256))]
    kinds += [1, 1] + [6] * 256
    merges = []
    plain = ["\n", "\t", SPACE, *(chr(c) for c in range(0x21, 0x7F))]
    for word in ("\n\n", SPACE * 2, *(SPACE + w for w in WORDS), *WORDS):
        for n in range(1, len(word)):
            if word[:n + 1] not in plain:
                plain.append(word[:n + 1])
                merges.append(f"{word[:n]} {word[n]}")
    return tokens + plain, kinds + [1] * len(plain), merges


GEMMA_TEXT = {"hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 4, "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "global_head_dim": 32,
              "num_global_key_value_heads": 1, "attention_k_eq_v": True, "final_logit_softcapping": 30.0, "layer_types": ["sliding_attention"] * 3 + ["full_attention"]}


def tiny_gemma4(seed: int = 0, window: int = 16) -> torch.nn.Module:
    """transformers' whole model with three layers that look at `window` tokens and one that looks at all (`GEMMA_TEXT`), and the part for pictures."""
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedConfig, Gemma4UnifiedTextConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedModel

    from graft_core_dev.text_check import fill_tiny

    tokens = gemma_vocabulary()[0]
    text = Gemma4UnifiedTextConfig(vocab_size=len(tokens), sliding_window=window, **GEMMA_TEXT)
    ids = {f"{kind}_token_id": tokens.index(f"<|{kind}|>") for kind in ("image", "video", "audio")}
    config = Gemma4UnifiedConfig(text_config=text.to_dict(), audio_config=None, **ids, vision_config={"mm_embed_dim": 64, "output_proj_dims": 64, "mm_posemb_size": 64})
    for c in (config, config.text_config):
        c._attn_implementation = "sdpa"
    return fill_tiny(Gemma4UnifiedModel(config), seed)


def write_gemma(path: Path, model: torch.nn.Module, *, exact: bool = False) -> Path:
    """The language model of `tiny_gemma4`, with its tokenizer and chat template in the header. `exact`: the weights as they are."""
    from graft_core.text.gguf.maps import DECODER, GEMMA

    names, c = {v: k for k, v in {**DECODER, **GEMMA}.items()}, model.config.text_config
    tokens, kinds, merges = gemma_vocabulary()
    w = gguf.GGUFWriter(str(path), arch="gemma4")
    w.add_name("tiny")
    w.add_block_count(c.num_hidden_layers)
    w.add_sliding_window(c.sliding_window)
    w.add_float32("gemma4.final_logit_softcapping", c.final_logit_softcapping)
    w.add_tokenizer_model("gemma4")
    w.add_token_list(tokens)
    w.add_token_types(kinds)
    w.add_token_merges(merges)
    w.add_chat_template((Path(__file__).parent / "gemma4_chat_template.jinja").read_text(encoding="utf-8"))
    for key, t in model.language_model.state_dict().items():
        t = t.detach().float()
        if key in ("embed_tokens.weight", "norm.weight"):
            name, kind = ("token_embd.weight", "Q8_0") if key.startswith("embed") else ("output_norm.weight", None)
        elif key.endswith(".layer_scalar"):
            name, kind = f"blk.{key.split('.')[1]}.layer_output_scale.weight", None
        else:
            _, i, rest = key.split(".", 2)
            base, _, suffix = rest.rpartition(".")
            name, kind = f"blk.{i}.{names[base]}.{suffix}", "Q4_0" if t.ndim == 2 else None
        arr = np.ascontiguousarray(t.numpy())
        data, raw = (arr, None) if kind is None or exact else _as(arr, kind)
        w.add_tensor(name, data, raw_dtype=raw)
    return _close(w, path)


def write_gemma_pictures(path: Path, model: torch.nn.Module) -> Path:
    """Its part for pictures as an mmproj file."""
    from graft_core.text.gguf.maps import GEMMA_VISION

    names = {v: k for k, v in GEMMA_VISION.items()}
    w = gguf.GGUFWriter(str(path), arch="clip")
    w.add_string("clip.vision.projector_type", "gemma4uv")
    for key, t in model.embed_vision.state_dict().items():
        t = t.detach().float()
        base, _, suffix = key.rpartition(".")
        name, t = ("v.position_embd.weight", t.transpose(0, 1)) if key == "pos_embedding" else (f"{names[base]}.{suffix}", t)
        if t.shape[-1] == 3 * 48 * 48:  # the pixels of a patch
            t = t.unflatten(-1, (48, 48, 3)).movedim(-1, -3).flatten(-3)
        w.add_tensor(name, np.ascontiguousarray(t.numpy()))
    w.add_tensor("mm.a.input_projection.weight", np.zeros((64, 640), dtype=np.float32))
    return _close(w, path)


def _close(w: gguf.GGUFWriter, path: Path) -> Path:
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def kernel(x: torch.Tensor, weight: torch.Tensor, group: int, qparams: torch.Tensor) -> torch.Tensor:
    """What `torch._weight_int4pack_mm` computes on a card, written from its tile layout one nibble at a time, for machines without one."""
    tiles, groups = weight.shape[:2]
    words = weight.reshape(tiles, groups, 8, 4).to(torch.int64) & 0xFFFFFFFF
    dense = torch.empty(tiles * 8, groups * 32)
    for p in range(32):  # nibble p of a row's 32: column p // 4 of every eight, in eight p % 4
        dense[:, (p % 4) * 8 + p // 4::32] = (((words[..., p // 8] >> (4 * (p % 8))) & 15).to(torch.float32)).transpose(1, 2).reshape(tiles * 8, groups)
    factor, offset = (v.repeat_interleave(group, dim=1) for v in qparams.to(torch.float32).permute(2, 1, 0))
    return (x.to(torch.float32) @ ((dense - 8) * factor + offset).T).to(x.dtype)
