"""The InfiniteTalk / MultiTalk network (MeiGen-AI/InfiniteTalk and MeiGen-AI/MultiTalk `wan/modules/multitalk_model.py`,
`wan/modules/attention.py`, `wan/utils/multitalk_utils.py`, Apache-2.0): the Wan 2.1 I2V 14B DiT of
`families/wan/network.py` with an audio branch.

- `audio_proj` (AudioProjModel): per latent frame, the wav2vec2 hidden states of a 5-frame window around each of its
  pixel frames (frame 0: one window of 5; the 4 pixel frames of a later latent frame: 3 + 1 + 1 + 3 = 8 window rows)
  through two linears and a third one to 32 tokens of 768 per person, LayerNorm.
- per block, after the text cross-attention and before the feed-forward: `norm_x` (LayerNorm with weight and bias) and
  `audio_cross_attn` (each latent frame's video tokens attend to that frame's audio tokens; q_linear, kv_linear, proj).
- two people (MultiTalk, InfiniteTalk multi): label RoPE. Each video token's position on a 1-D axis comes from how strongly
  it attends, in the block's self-attention, to the first latent frame's tokens inside each person's region (person 1 in
  0..4, person 2 in 20..24, background 12); the audio tokens of person 1 sit at 2 and person 2's at 22.

Module and parameter names are the release's (`audio_proj.proj1`, `audio_proj.proj1_vf`, `audio_proj.proj2`,
`audio_proj.proj3`, `audio_proj.norm`, `blocks.N.audio_cross_attn.{q_linear,kv_linear,proj}`, `blocks.N.norm_x`), so the
InfiniteTalk / MultiTalk files load as they are on top of the base model's names.

What changes against the reference: the residual stream stays float32 (as the base Wan network here), attention goes
through the shared call site, the attention map of the two-person path is computed in chunks of query tokens with a
float32 softmax and is skipped for a single person (the reference computes it and does not use it).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_core.families.wan.network import SelfAttention, WanBlock, WanConfig, WanModel, _layer_norm, _lin, apply_rope

WINDOW = 5  # audio_window: wav2vec2 frames around each pixel frame
VAE_SCALE = 4  # pixel frames per latent frame after the first
PERSON_RANGES = ((0.0, 4.0), (20.0, 24.0))  # class_interval 4 at both ends of class_range 24
BACKGROUND = 12.0  # class_range // 2
HEAD_SPLIT = 10  # get_attn_map_with_target averages the heads in 10 groups
MAX_PEOPLE = 2


@dataclass(frozen=True)
class TalkConfig:
    """The base DiT's sizes and the audio branch's (from the InfiniteTalk / MultiTalk file)."""

    base: WanConfig
    audio_in: int = WINDOW * 12 * 768  # proj1 input: window x wav2vec2 layers x width
    intermediate: int = 512
    output_dim: int = 768
    context_tokens: int = 32
    norm_output_audio: bool = True
    norm_input_visual: bool = True

    @property
    def feature_width(self) -> int:
        """Values per wav2vec2 frame (layers x width: 12 x 768 for chinese-wav2vec2-base)."""
        return self.audio_in // WINDOW

    @property
    def audio_in_vf(self) -> int:
        return self.feature_width * (WINDOW + VAE_SCALE - 1)


def talk_config_from(names: dict[str, Any], base: WanConfig) -> TalkConfig:
    """The audio branch's sizes from a header by network names (the InfiniteTalk / MultiTalk file, or a merged file)."""

    def shape(key: str) -> tuple[int, ...]:
        value = names[key]
        return tuple(int(d) for d in getattr(value, "shape", value))

    p1, p1vf = shape("audio_proj.proj1.weight"), shape("audio_proj.proj1_vf.weight")
    p2, p3 = shape("audio_proj.proj2.weight"), shape("audio_proj.proj3.weight")
    kv, q = shape("blocks.0.audio_cross_attn.kv_linear.weight"), shape("blocks.0.audio_cross_attn.q_linear.weight")
    if p1[1] % WINDOW or p1vf[1] != p1[1] // WINDOW * (WINDOW + VAE_SCALE - 1):
        raise ValueError(f"audio projection inputs {p1[1]} / {p1vf[1]} are not windows of {WINDOW} and {WINDOW + VAE_SCALE - 1} frames")
    layers = {int(k.split(".")[1]) for k in names if k.startswith("blocks.") and ".audio_cross_attn." in k}
    if q[0] != base.dim or len(layers) != base.num_layers:
        raise ValueError(f"the audio branch is for a {q[0]}-wide model with {len(layers)} blocks; the Wan model is {base.dim} wide with "
                         f"{base.num_layers} blocks (InfiniteTalk and MultiTalk run on Wan 2.1 I2V 14B)")
    out = kv[1]
    if p3[0] % out:
        raise ValueError(f"audio projection output {p3[0]} is not a whole number of {out}-wide tokens")
    return TalkConfig(base=base, audio_in=p1[1], intermediate=p2[0], output_dim=out, context_tokens=p3[0] // out,
                      norm_output_audio="audio_proj.norm.weight" in names, norm_input_visual="blocks.0.norm_x.weight" in names)


def split_windows(audio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """`[R, F, 5, L, C]` windows of F = 4n + 1 pixel frames -> (`[R, 1, 5, L, C]` of frame 0, `[R, n, 8, L, C]` of the later
    latent frames: the first pixel frame's window up to its middle, the middle of the two inner ones, the last one's from
    its middle), as the reference's forward."""
    frames = audio.shape[1]
    if (frames - 1) % VAE_SCALE:
        raise ValueError(f"audio windows of {frames} frames: expected 4n+1")
    first = audio[:, :1]
    later = audio[:, 1:].unflatten(1, ((frames - 1) // VAE_SCALE, VAE_SCALE))  # [R, n, 4, W, L, C]
    mid = WINDOW // 2
    parts = (later[:, :, :1, : mid + 1], later[:, :, 1:-1, mid : mid + 1], later[:, :, -1:, mid:])
    return first, torch.cat([p.flatten(2, 3) for p in parts], dim=2)


def rope_1d(pos: torch.Tensor, head_dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    """cos / sin `[N, head_dim / 2]` of positions `pos [N]` (RotaryPositionalEmbedding1D, base 10000, float32; adjacent
    channel pairs, as `apply_rope`)."""
    inv = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2, device=pos.device)[: head_dim // 2].float() / head_dim))
    ang = pos.float()[:, None] * inv[None]
    return torch.cos(ang), torch.sin(ang)


def _scale(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, to: tuple[float, float], eps: float = 1e-8) -> torch.Tensor:
    return (x - lo) / (hi - lo + eps) * (to[1] - to[0]) + to[0]


def token_positions(maps: torch.Tensor) -> torch.Tensor:
    """Label positions `[N]` of the video tokens from the person / background attention maps `[3, N]` (each person's map
    rescaled into its range; a token takes the range of its largest map, the background's is a constant)."""
    maps = maps.float()
    people = [_scale(maps[i], maps[i].min(), maps[i].max(), PERSON_RANGES[i]) for i in range(MAX_PEOPLE)]
    table = torch.stack([*people, torch.full_like(people[0], BACKGROUND)], dim=1)  # [N, 3]
    return table.gather(1, maps.argmax(dim=0, keepdim=True).T)[:, 0]


def audio_positions(tokens: int, frames: int, device: torch.device) -> torch.Tensor:
    """Label positions of the audio tokens `[frames * tokens]`: person 1's half at the middle of its range, person 2's at
    the middle of its own."""
    per = torch.empty(tokens, device=device)
    per[: tokens // 2] = sum(PERSON_RANGES[0]) / 2
    per[tokens // 2 :] = sum(PERSON_RANGES[1]) / 2
    return per.repeat(frames)


def ref_maps(q: torch.Tensor, k: torch.Tensor, masks: torch.Tensor, ref_tokens: int, chunk: int = 0) -> torch.Tensor:
    """How much each video token attends to each region of the first latent frame: `q`, `k` `[N, H, D]` after RoPE,
    `masks [M, ref_tokens]` (0 / 1 over the first frame's tokens) -> `[M, N]` (softmax over the first frame's keys, masked
    sum over the region's size, mean over the heads; the reference's 10 head groups use the first 10 x (H // 10) heads)."""
    heads, dim = q.shape[1], q.shape[2]
    use = heads if heads < HEAD_SPLIT else heads // HEAD_SPLIT * HEAD_SPLIT
    qs = q[:, :use].float() * dim**-0.5
    kr = k[:ref_tokens, :use].float()
    m = masks.to(q.device, torch.float32)
    size = m.sum(-1).clamp_min(1.0)
    n = q.shape[0]
    chunk = chunk or max(1, (1 << 27) // max(1, use * ref_tokens))
    out = torch.empty(m.shape[0], n, device=q.device)
    for s in range(0, n, chunk):
        a = torch.einsum("nhd,mhd->hnm", qs[s : s + chunk], kr).softmax(-1)  # [H, c, ref]
        out[:, s : s + chunk] = torch.einsum("hnm,km->kn", a, m) / (size[:, None] * use)
    return out


@dataclass
class TalkState:
    """The audio inputs of one network call, per batch row: audio tokens `[T, people x 32, 768]`, the person count and
    the token masks `[3, h x w]` of the two-person path (None for one person)."""

    tokens: list[torch.Tensor]
    people: list[int]
    masks: list[torch.Tensor | None]
    ref_tokens: int

    @property
    def maps_needed(self) -> bool:
        return any(m is not None for m in self.masks)


class _Holder:
    """The call's TalkState, shared by the model and its blocks (a plain object: not a module, not in the state dict)."""

    state: TalkState | None = None


class AudioProjection(nn.Module):
    """`audio_proj`: windows -> 32 tokens of 768 per latent frame and person."""

    def __init__(self, cfg: TalkConfig):
        super().__init__()
        self.tokens, self.out = cfg.context_tokens, cfg.output_dim
        self.proj1 = nn.Linear(cfg.audio_in, cfg.intermediate)
        self.proj1_vf = nn.Linear(cfg.audio_in_vf, cfg.intermediate)
        self.proj2 = nn.Linear(cfg.intermediate, cfg.intermediate)
        self.proj3 = nn.Linear(cfg.intermediate, cfg.context_tokens * cfg.output_dim)
        self.norm = nn.LayerNorm(cfg.output_dim) if cfg.norm_output_audio else nn.Identity()

    def forward(self, audio: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """`audio [R, F, 5, L, C]` (one row per person) -> `[R, T, 32, 768]` float32."""
        first, later = split_windows(audio)
        a = F.relu(_lin(self.proj1, first.flatten(2).to(dtype), dtype).float())
        b = F.relu(_lin(self.proj1_vf, later.flatten(2).to(dtype), dtype).float())
        c = F.relu(_lin(self.proj2, torch.cat([a, b], dim=1).to(dtype), dtype).float())
        tokens = _lin(self.proj3, c.to(dtype), dtype).float().unflatten(-1, (self.tokens, self.out))
        if isinstance(self.norm, nn.LayerNorm):
            tokens = _layer_norm(tokens, self.norm.eps, self.norm)
        return tokens


class AudioCrossAttention(nn.Module):
    """`audio_cross_attn` (SingleStreamMutiAttention without q/k norms): per latent frame, its video tokens attend to its
    audio tokens; with two people both sides are label-rotated (`token_positions`, `audio_positions`)."""

    def __init__(self, dim: int, audio_dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.q_linear = nn.Linear(dim, dim)
        self.kv_linear = nn.Linear(audio_dim, dim * 2)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, tokens: torch.Tensor, frames: int, dtype: torch.dtype, pos: torch.Tensor | None = None) -> torch.Tensor:
        """`x [N, dim]` one row's video tokens (N = frames x S), `tokens [frames, M, C]` -> `[N, dim]`."""
        n, dim = x.shape
        h = self.heads
        q = _lin(self.q_linear, x, dtype).to(dtype).view(frames, n // frames, h, dim // h)
        m = tokens.shape[1]
        kv = _lin(self.kv_linear, tokens.to(dtype), dtype).to(dtype).view(frames, m, 2, h, dim // h)
        k, v = kv[:, :, 0], kv[:, :, 1]
        if pos is not None:
            q = apply_rope(q.reshape(1, n, h, -1), rope_1d(pos, dim // h)).view(frames, n // frames, h, -1)
            k = apply_rope(k.reshape(1, frames * m, h, -1), rope_1d(audio_positions(m, frames, x.device), dim // h)).view(frames, m, h, -1)
        out = attention(q, k, v, layout="bshd").reshape(n, dim)
        return _lin(self.proj, out, dtype)


class TalkSelfAttention(SelfAttention):
    """The Wan self-attention, also returning each row's person / background attention maps when asked."""

    def forward(self, x: torch.Tensor, freqs: tuple[torch.Tensor, torch.Tensor], dtype: torch.dtype,  # type: ignore[override]
                state: TalkState | None = None) -> tuple[torch.Tensor, list[torch.Tensor | None] | None]:
        q = self.norm_q(_lin(self.q, x, dtype)).to(dtype).unflatten(-1, (self.heads, -1))
        k = self.norm_k(_lin(self.k, x, dtype)).to(dtype).unflatten(-1, (self.heads, -1))
        v = _lin(self.v, x, dtype).to(dtype).unflatten(-1, (self.heads, -1))
        q, k = apply_rope(q, freqs), apply_rope(k, freqs)
        out = attention(q, k, v, layout="bshd").flatten(2)
        maps = None
        if state is not None and state.maps_needed:
            with torch.no_grad():
                maps = [None if m is None else ref_maps(q[b], k[b], m, state.ref_tokens) for b, m in enumerate(state.masks)]
        return _lin(self.o, out, dtype), maps


class TalkBlock(WanBlock):
    """A Wan block with the audio cross-attention between the text cross-attention and the feed-forward."""

    def __init__(self, cfg: TalkConfig, holder: _Holder):
        super().__init__(cfg.base)
        d, eps = cfg.base.dim, cfg.base.eps
        self.holder = holder
        self.self_attn = TalkSelfAttention(d, cfg.base.num_heads, eps)
        self.audio_cross_attn = AudioCrossAttention(d, cfg.output_dim, cfg.base.num_heads)
        self.norm_x = nn.LayerNorm(d, eps, elementwise_affine=True) if cfg.norm_input_visual else nn.Identity()

    def forward(self, x: torch.Tensor, e0: torch.Tensor, context: torch.Tensor, img_len: int,
                freqs: tuple[torch.Tensor, torch.Tensor], dtype: torch.dtype) -> torch.Tensor:
        state = self.holder.state
        mod = self.modulation.float()
        if e0.ndim == 4:
            e = [c.squeeze(2) for c in (mod.unsqueeze(0) + e0).chunk(6, dim=2)]
        else:
            e = list((mod + e0).chunk(6, dim=1))
        y, maps = self.self_attn((_layer_norm(x, self.eps) * (1 + e[1]) + e[0]).to(dtype), freqs, dtype, state)
        x = x + y.float() * e[2]
        cross_in = _layer_norm(x, self.eps, self.norm3) if isinstance(self.norm3, nn.LayerNorm) else x
        x = x + self.cross_attn(cross_in.to(dtype), context, img_len, dtype).float()
        if state is not None:
            xa = (_layer_norm(x, self.eps, self.norm_x) if isinstance(self.norm_x, nn.LayerNorm) else x).to(dtype)
            rows = []
            for b in range(x.shape[0]):
                tokens = state.tokens[b]
                pos = token_positions(maps[b]) if maps is not None and maps[b] is not None else None
                rows.append(self.audio_cross_attn(xa[b], tokens, tokens.shape[0], dtype, pos))
            x = x + torch.stack(rows).float()
        h = self.ffn[1](_lin(self.ffn[0], (_layer_norm(x, self.eps) * (1 + e[4]) + e[3]).to(dtype), dtype))
        return x + _lin(self.ffn[2], h, dtype).float() * e[5]


class InfiniteTalkModel(WanModel):
    """Wan 2.1 I2V 14B with the InfiniteTalk / MultiTalk audio branch. `forward(x, t, context, clip, talk=...)` as the Wan
    model's, `talk` one dict per batch row: `audio` `[people, F, 5, L, C]` wav2vec2 windows of the clip's F = 4n + 1 pixel
    frames (None: silence, one person), `masks` `[3, h, w]` the latent-size regions of person 1, person 2 and the
    background (two people only). Without `talk` (and no `pending_talk`) it is the plain Wan model."""

    def __init__(self, cfg: TalkConfig):
        super().__init__(cfg.base)
        self.talk = cfg
        self.holder = _Holder()
        self.pending_talk: list[dict] | None = None
        self.blocks = nn.ModuleList([TalkBlock(cfg, self.holder) for _ in range(cfg.base.num_layers)])
        self.audio_proj = AudioProjection(cfg)

    def _state(self, talk: list[dict], x: torch.Tensor) -> TalkState:
        b, _c, frames, h, w = x.shape
        if len(talk) != b:
            raise ValueError(f"{len(talk)} audio rows for a batch of {b}")
        pixels = 1 + VAE_SCALE * (frames - 1)
        grid = (frames, h // 2, w // 2)
        dt, dev = self.compute_dtype, x.device
        tokens, people, masks, cache = [], [], [], {}
        for row in talk:
            audio = row.get("audio")
            key = id(audio)
            if key not in cache:
                if audio is None:
                    audio = torch.zeros(1, pixels, WINDOW, self.talk.feature_width, device=dev)
                    shaped = audio.unsqueeze(-2)
                else:
                    shaped = torch.as_tensor(audio).to(dev, torch.float32)
                    if shaped.shape[1] != pixels or shaped.shape[2] != WINDOW or shaped.shape[3:].numel() != self.talk.feature_width:
                        raise g.UserError(f"the speech windows are {tuple(shaped.shape[1:])} for a {pixels}-frame latent; this model takes "
                                          f"{self.talk.feature_width} values per wav2vec2 frame (12 hidden states of 768: chinese-wav2vec2-base): "
                                          "use the clip's own Wan InfiniteTalk to video node and that audio encoder")
                    shaped = shaped.flatten(3).unsqueeze(-2)
                if shaped.shape[0] > MAX_PEOPLE:
                    raise g.UserError(f"InfiniteTalk takes one or two people, got {shaped.shape[0]}")
                per = self.audio_proj(shaped, dt)  # [P, T, 32, C]
                cache[key] = (per.permute(1, 0, 2, 3).flatten(1, 2).to(dt), per.shape[0])
            tok, n = cache[key]
            tokens.append(tok)
            people.append(n)
            mk = row.get("masks")
            if n > 1:
                if mk is None:
                    raise g.UserError("two people need their regions (Wan InfiniteTalk to video sets them)")
                m = F.interpolate(torch.as_tensor(mk, dtype=torch.float32)[None].to(dev), size=grid[1:], mode="nearest")[0]
                masks.append((m > 0).flatten(1).float())
            else:
                masks.append(None)
        return TalkState(tokens=tokens, people=people, masks=masks, ref_tokens=grid[1] * grid[2])

    def forward(self, x: torch.Tensor, t: torch.Tensor, context: torch.Tensor, clip: torch.Tensor | None = None, *,
                talk: list[dict] | None = None, patch_ctx: Any = None, **unused: Any) -> torch.Tensor:
        talk = talk if talk is not None else self.pending_talk
        if talk is None:
            return super().forward(x, t, context, clip, patch_ctx=patch_ctx, **unused)
        self.holder.state = self._state(talk, x)
        try:
            return super().forward(x, t, context, clip, patch_ctx=patch_ctx, **unused)
        finally:
            self.holder.state = None
