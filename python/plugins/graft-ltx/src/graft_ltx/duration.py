"""The LTX-2.5 duration head: the natural length of the shot a prompt describes, in seconds (diffusers 0.43
`pipelines/ltx2/duration_head.py`, Apache-2.0, ported onto Graft's attention call site).

The head reads the outputs of the DiT file's two text connectors (video 4096 wide, audio 2048 wide; `dit.adapter`), projects
each into a 256-wide pool space with a learnt modality embedding, pools them with one learnt query (4 heads, no mask: the
connectors' registers replace the padding) and turns the pooled vector into a log-duration with a tanh-GELU MLP.

Files: the release ships it as its own small file (`model_patches/ltx-2.5-duration-head-bf16.safetensors`). Both layouts are
read: diffusers names (`attention_pooler.to_q` / `to_k` / `to_v` / `to_out`) and the reference names, whose pooler is one
`nn.MultiheadAttention` (`attention_pooler.cross_attn.in_proj_weight` split into q, k, v; `out_proj` -> `to_out`), under
the prefixes `model.diffusion_model.duration_head.`, `diffusion_model.duration_head.` or `duration_head.`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import nn

from graft_core.toolkit.attention import attention
from graft_core.toolkit.video import parse_rule, valid_frames

PREFIXES = ("model.diffusion_model.duration_head.", "diffusion_model.duration_head.", "duration_head.")
MARKER = "video_modality_emb"
HEADS = 4


class Pooler(nn.Module):
    def __init__(self, width: int, queries: int, heads: int):
        super().__init__()
        self.heads = heads
        self.query_tokens = nn.Parameter(torch.zeros(queries, width))
        self.to_q = nn.Linear(width, width)
        self.to_k = nn.Linear(width, width)
        self.to_v = nn.Linear(width, width)
        self.to_out = nn.Linear(width, width)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        q = self.to_q(self.query_tokens.unsqueeze(0).expand(tokens.shape[0], -1, -1)).unflatten(2, (self.heads, -1))
        k = self.to_k(tokens).unflatten(2, (self.heads, -1))
        v = self.to_v(tokens).unflatten(2, (self.heads, -1))
        return self.to_out(attention(q, k, v, layout="bshd").flatten(2, 3))


class DurationHead(nn.Module):
    def __init__(self, video: int = 4096, audio: int = 2048, width: int = 256, queries: int = 1, heads: int = HEADS, hidden: int = 256):
        super().__init__()
        self.video_input_proj = nn.Linear(video, width)
        self.video_modality_emb = nn.Parameter(torch.zeros(width))
        self.audio_input_proj = nn.Linear(audio, width)
        self.audio_modality_emb = nn.Parameter(torch.zeros(width))
        self.attention_pooler = Pooler(width, queries, heads)
        self.mlp_hidden = nn.Linear(width * queries, hidden)
        self.mlp_out = nn.Linear(hidden, 1)

    def forward(self, video: torch.Tensor | None = None, audio: torch.Tensor | None = None) -> torch.Tensor:
        """Connector outputs `[B, S, 4096]` / `[B, S, 2048]` (either or both) -> seconds `[B]`."""
        dt = self.mlp_out.weight.dtype
        groups = []
        if video is not None:
            groups.append(self.video_input_proj(video.to(dt)) + self.video_modality_emb)
        if audio is not None:
            groups.append(self.audio_input_proj(audio.to(dt)) + self.audio_modality_emb)
        if not groups:
            raise ValueError("the duration head needs the video or the audio text features")
        pooled = self.attention_pooler(torch.cat(groups, dim=1)).flatten(1)
        return self.mlp_out(torch.nn.functional.gelu(self.mlp_hidden(pooled), approximate="tanh")).squeeze(-1).exp()


def convert(state: dict[str, Any]) -> dict[str, Any]:
    """Prefix-stripped tensors under the module's names (the reference `nn.MultiheadAttention` pooler split into q, k, v)."""
    for prefix in PREFIXES:
        if any(k.startswith(prefix) for k in state):
            state = {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
            break
    out = {}
    mha = "attention_pooler.cross_attn."
    for key, value in state.items():
        if key.startswith(mha + "in_proj_"):
            leaf = key[len(mha + "in_proj_"):]
            for name, part in zip(("to_q", "to_k", "to_v"), torch.as_tensor(value).chunk(3, dim=0)):
                out[f"attention_pooler.{name}.{leaf}"] = part
        elif key.startswith(mha + "out_proj."):
            out["attention_pooler.to_out." + key[len(mha + "out_proj."):]] = value
        else:
            out[key] = value
    return out


def is_duration_head(names: Any) -> bool:
    return any(str(k).endswith(MARKER) for k in names)


def load(path: str | Path, dtype: torch.dtype = torch.float32, heads: int | None = None) -> DurationHead:
    from graft_core.toolkit.weights import open_state_dict, read_header

    _, meta = read_header(path)
    state = convert({k: v for k, v in open_state_dict(path).items()})
    if MARKER not in state or "video_input_proj.weight" not in state:
        raise ValueError(f"{Path(path).name} is not an LTX-2.5 duration head (no {MARKER})")
    width, video = (int(n) for n in state["video_input_proj.weight"].shape)
    audio = int(state["audio_input_proj.weight"].shape[1])
    queries = int(state["attention_pooler.query_tokens"].shape[0])
    hidden = int(state["mlp_hidden.weight"].shape[0])
    if heads is None:
        import json

        try:
            heads = int(json.loads(meta.get("config", "{}")).get("num_pooler_heads", HEADS))
        except (ValueError, AttributeError, TypeError):
            heads = HEADS
    with torch.device("meta"):
        module = DurationHead(video, audio, width, queries, heads, hidden)
    want = module.state_dict()
    missing, unexpected = sorted(set(want) - set(state)), sorted(set(state) - set(want))
    if missing or unexpected:
        raise ValueError(f"{Path(path).name}: not the duration-head layout (missing {missing[:3]}, unexpected {unexpected[:3]})")
    module.load_state_dict({k: torch.as_tensor(state[k]).to(dtype) for k in want}, assign=True)
    return module.eval().requires_grad_(False)


def frames_for(seconds: float, fps: float, low: float, high: float, step: int = 8) -> int:
    """diffusers `predict_num_frames`: clamp to [low, high] seconds, then floor to the 8n+1 grid (up one step when that
    undershoots the minimum, or the nearer grid point when no grid point fits the bounds)."""
    lo = max(1, round(low * fps))
    hi = round(high * fps)
    want = max(lo, min(round(seconds * fps), hi))
    n = valid_frames(parse_rule(f"{step}n+1"), want)
    if n < lo:
        up = n + step
        if up <= hi or abs(up - want) < abs(n - want):
            n = up
    return n
