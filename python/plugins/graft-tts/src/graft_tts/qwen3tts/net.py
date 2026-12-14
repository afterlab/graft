"""Qwen3-TTS networks (QwenLM/Qwen3-TTS, Apache-2.0), rewritten on plain torch: the talker LM, the code predictor, the speaker encoder
and the 12.5 Hz speech tokenizer's decoder. Batch size is one throughout (so the talker's multimodal RoPE, whose three position
streams are equal for an unpadded sequence, is plain RoPE), and the KV cache is a list of tensors. Parameter names match the
checkpoints."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from .config import CodecConfig, LMConfig, ModelConfig, SpeakerConfig

# ---------------------------------------------------------------- decoder-only LM pieces


class RMSNorm(nn.Module):
    def __init__(self, size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def rope_tables(positions: torch.Tensor, dim: int, theta: float, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin [T, dim] for integer positions [T] (float32 math, as upstream)."""
    inv = 1.0 / (theta ** (torch.arange(0, dim, 2, device=positions.device, dtype=torch.float32) / dim))
    freqs = positions.float()[:, None] * inv[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos().to(dtype), emb.sin().to(dtype)


class KVCache:
    """Per-layer key and value tensors [1, kv_heads, S, head_dim], grown by concatenation."""

    def __init__(self, layers: int):
        self.k: list[torch.Tensor | None] = [None] * layers
        self.v: list[torch.Tensor | None] = [None] * layers

    @property
    def length(self) -> int:
        return 0 if self.k[0] is None else int(self.k[0].shape[2])

    def update(self, i: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.k[i] is not None:
            k, v = torch.cat([self.k[i], k], dim=2), torch.cat([self.v[i], v], dim=2)
        self.k[i], self.v[i] = k, v
        return k, v


class Attention(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = c.heads, c.kv_heads, c.head_dim
        self.q_proj = nn.Linear(c.hidden, c.heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False)
        self.q_norm = RMSNorm(c.head_dim, c.eps)
        self.k_norm = RMSNorm(c.head_dim, c.eps)

    def forward(self, x, cos, sin, cache: KVCache | None, layer: int) -> torch.Tensor:
        b, t, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, t, self.heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, t, self.kv_heads, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        if cache is not None:
            k, v = cache.update(layer, k, v)
        # a multi-token step only ever runs on an empty cache (prefill), so it is plain causal attention
        out = F.scaled_dot_product_attention(q, k, v, is_causal=t > 1, enable_gqa=self.heads != self.kv_heads)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))


class MLP(nn.Module):
    def __init__(self, hidden: int, inner: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden, inner, bias=False)
        self.up_proj = nn.Linear(hidden, inner, bias=False)
        self.down_proj = nn.Linear(inner, hidden, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Layer(nn.Module):
    def __init__(self, c: LMConfig):
        super().__init__()
        self.self_attn = Attention(c)
        self.mlp = MLP(c.hidden, c.intermediate)
        self.input_layernorm = RMSNorm(c.hidden, c.eps)
        self.post_attention_layernorm = RMSNorm(c.hidden, c.eps)

    def forward(self, x, cos, sin, cache, i):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, cache, i)
        return x + self.mlp(self.post_attention_layernorm(x))


class Stack(nn.Module):
    """Decoder layers plus the final norm (the embeddings live in the subclasses so parameter names match)."""

    def __init__(self, c: LMConfig):
        super().__init__()
        self.cfg = c
        self.layers = nn.ModuleList([Layer(c) for _ in range(c.layers)])
        self.norm = RMSNorm(c.hidden, c.eps)

    def run(self, h: torch.Tensor, cache: KVCache | None) -> torch.Tensor:
        start = cache.length if cache is not None else 0
        pos = torch.arange(start, start + h.shape[1], device=h.device)
        cos, sin = rope_tables(pos, self.cfg.head_dim, self.cfg.rope_theta, h.dtype)
        for i, layer in enumerate(self.layers):
            h = layer(h, cos, sin, cache, i)
        return self.norm(h)


class TalkerModel(Stack):
    def __init__(self, c: LMConfig, text_vocab: int, text_hidden: int):
        super().__init__(c)
        self.codec_embedding = nn.Embedding(c.vocab, c.hidden)
        self.text_embedding = nn.Embedding(text_vocab, text_hidden)


class ResizeMLP(nn.Module):
    def __init__(self, inp: int, inner: int, out: int):
        super().__init__()
        self.linear_fc1 = nn.Linear(inp, inner, bias=True)
        self.linear_fc2 = nn.Linear(inner, out, bias=True)

    def forward(self, x):
        return self.linear_fc2(F.silu(self.linear_fc1(x)))


class PredictorModel(Stack):
    def __init__(self, c: LMConfig, embed_dim: int, groups: int):
        super().__init__(c)
        self.codec_embedding = nn.ModuleList([nn.Embedding(c.vocab, embed_dim) for _ in range(groups - 1)])


class CodePredictor(nn.Module):
    """Predicts codebooks 1..15 of one frame from the talker's hidden state and codebook 0."""

    def __init__(self, c: LMConfig, talker_hidden: int, groups: int):
        super().__init__()
        self.cfg = c
        self.model = PredictorModel(c, talker_hidden, groups)
        self.lm_head = nn.ModuleList([nn.Linear(c.hidden, c.vocab, bias=False) for _ in range(groups - 1)])
        if c.hidden != talker_hidden:
            self.small_to_mtp_projection = nn.Linear(talker_hidden, c.hidden, bias=True)
        else:
            self.small_to_mtp_projection = nn.Identity()

    def project(self, x):
        return self.small_to_mtp_projection(x)


class Talker(nn.Module):
    def __init__(self, c: ModelConfig):
        super().__init__()
        t = c.talker
        self.model = TalkerModel(t, c.text_vocab, c.text_hidden)
        self.text_projection = ResizeMLP(c.text_hidden, c.text_hidden, t.hidden)
        self.codec_head = nn.Linear(t.hidden, t.vocab, bias=False)
        self.code_predictor = CodePredictor(c.predictor, t.hidden, c.code_groups)

    def text_embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.text_projection(self.model.text_embedding(ids))

    def codec_embed(self, ids: torch.Tensor) -> torch.Tensor:
        return self.model.codec_embedding(ids)


# ---------------------------------------------------------------- speaker encoder (ECAPA-TDNN)


class TDNN(nn.Module):
    def __init__(self, inp: int, out: int, kernel: int, dilation: int):
        super().__init__()
        self.conv = nn.Conv1d(inp, out, kernel, dilation=dilation, padding="same", padding_mode="reflect")

    def forward(self, x):
        return F.relu(self.conv(x))


class Res2Net(nn.Module):
    def __init__(self, ch: int, scale: int, kernel: int, dilation: int):
        super().__init__()
        self.scale = scale
        self.blocks = nn.ModuleList([TDNN(ch // scale, ch // scale, kernel, dilation) for _ in range(scale - 1)])

    def forward(self, x):
        outs: list[torch.Tensor] = []
        prev = None
        for i, part in enumerate(torch.chunk(x, self.scale, dim=1)):
            if i == 0:
                prev = part
            elif i == 1:
                prev = self.blocks[0](part)
            else:
                prev = self.blocks[i - 1](part + prev)
            outs.append(prev)
        return torch.cat(outs, dim=1)


class SqueezeExcite(nn.Module):
    def __init__(self, ch: int, se: int):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, se, 1, padding="same", padding_mode="reflect")
        self.conv2 = nn.Conv1d(se, ch, 1, padding="same", padding_mode="reflect")

    def forward(self, x):
        s = torch.sigmoid(self.conv2(F.relu(self.conv1(x.mean(dim=2, keepdim=True)))))
        return x * s


class SERes2NetBlock(nn.Module):
    def __init__(self, inp: int, out: int, scale: int, se: int, kernel: int, dilation: int):
        super().__init__()
        self.tdnn1 = TDNN(inp, out, 1, 1)
        self.res2net_block = Res2Net(out, scale, kernel, dilation)
        self.tdnn2 = TDNN(out, out, 1, 1)
        self.se_block = SqueezeExcite(out, se)

    def forward(self, x):
        return self.se_block(self.tdnn2(self.res2net_block(self.tdnn1(x)))) + x


class AttentiveStatsPooling(nn.Module):
    def __init__(self, ch: int, attention: int):
        super().__init__()
        self.tdnn = TDNN(ch * 3, attention, 1, 1)
        self.conv = nn.Conv1d(attention, ch, 1, padding="same", padding_mode="reflect")

    @staticmethod
    def _stats(x, w):
        mean = (w * x).sum(2)
        std = torch.sqrt((w * (x - mean.unsqueeze(2)).pow(2)).sum(2).clamp(1e-12))
        return mean, std

    def forward(self, x):  # one full-length utterance: the mask is all ones
        t = x.shape[-1]
        mean, std = self._stats(x, torch.full((x.shape[0], 1, t), 1.0 / t, dtype=x.dtype, device=x.device))
        att = torch.cat([x, mean.unsqueeze(2).expand(-1, -1, t), std.unsqueeze(2).expand(-1, -1, t)], dim=1)
        att = F.softmax(self.conv(torch.tanh(self.tdnn(att))), dim=2)
        mean, std = self._stats(x, att)
        return torch.cat((mean, std), dim=1).unsqueeze(2)


class SpeakerEncoder(nn.Module):
    def __init__(self, c: SpeakerConfig):
        super().__init__()
        self.blocks = nn.ModuleList([TDNN(c.mel_dim, c.channels[0], c.kernels[0], c.dilations[0])])
        for i in range(1, len(c.channels) - 1):
            self.blocks.append(SERes2NetBlock(c.channels[i - 1], c.channels[i], c.res2net_scale, c.se_channels, c.kernels[i], c.dilations[i]))
        self.mfa = TDNN(c.channels[-1], c.channels[-1], c.kernels[-1], c.dilations[-1])
        self.asp = AttentiveStatsPooling(c.channels[-1], c.attention_channels)
        self.fc = nn.Conv1d(c.channels[-1] * 2, c.enc_dim, 1, padding="same", padding_mode="reflect")

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel [B, frames, 128] -> x-vector [B, enc_dim]."""
        x = mel.transpose(1, 2)
        feats = []
        for block in self.blocks:
            x = block(x)
            feats.append(x)
        x = self.mfa(torch.cat(feats[1:], dim=1))
        return self.fc(self.asp(x)).squeeze(-1)


def speaker_mel(wave: torch.Tensor, filters: torch.Tensor) -> torch.Tensor:
    """Log mel of one 24 kHz mono waveform [S] -> [1, frames, 128] (n_fft 1024, hop 256, 128 Slaney mels up to 12 kHz)."""
    n_fft, hop = 1024, 256
    y = F.pad(wave.float()[None, None], ((n_fft - hop) // 2,) * 2, mode="reflect")[:, 0]
    spec = torch.stft(y, n_fft, hop_length=hop, win_length=n_fft, window=torch.hann_window(n_fft, device=y.device), center=False,
                      return_complex=True)
    mag = torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)
    mel = torch.matmul(filters.to(y.device), mag)
    return torch.log(torch.clamp(mel, min=1e-5)).transpose(1, 2)


# ---------------------------------------------------------------- speech tokenizer decoder (codes -> 24 kHz audio)


class CausalConv(nn.Module):
    def __init__(self, inp, out, kernel, dilation=1, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv1d(inp, out, kernel, stride=stride, dilation=dilation, groups=groups)
        self.stride = stride
        self.kernel = (kernel - 1) * dilation + 1
        self.pad = self.kernel - stride

    def forward(self, x):
        n = x.shape[-1]
        frames = (n - self.kernel + self.pad) / self.stride + 1
        extra = (math.ceil(frames) - 1) * self.stride + (self.kernel - self.pad) - n
        return self.conv(F.pad(x, (self.pad, extra)))


class CausalTransConv(nn.Module):
    def __init__(self, inp, out, kernel, stride):
        super().__init__()
        self.conv = nn.ConvTranspose1d(inp, out, kernel, stride=stride)
        self.right = kernel - stride

    def forward(self, x):
        x = self.conv(x)
        return x[..., : x.shape[-1] - self.right] if self.right > 0 else x


class ConvNeXt(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = CausalConv(dim, dim, 7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(1e-6 * torch.ones(dim))

    def forward(self, x):
        y = self.dwconv(x).permute(0, 2, 1)
        y = self.pwconv2(F.gelu(self.pwconv1(self.norm(y)))) * self.gamma
        return x + y.permute(0, 2, 1)


class SnakeBeta(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(ch))
        self.beta = nn.Parameter(torch.zeros(ch))

    def forward(self, x):
        a, b = torch.exp(self.alpha)[None, :, None], torch.exp(self.beta)[None, :, None]
        return x + (1.0 / (b + 1e-9)) * torch.sin(x * a).pow(2)


class ResUnit(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.act1 = SnakeBeta(dim)
        self.conv1 = CausalConv(dim, dim, 7, dilation=dilation)
        self.act2 = SnakeBeta(dim)
        self.conv2 = CausalConv(dim, dim, 1)

    def forward(self, x):
        return x + self.conv2(self.act2(self.conv1(self.act1(x))))


class DecoderBlock(nn.Module):
    def __init__(self, c: CodecConfig, i: int):
        super().__init__()
        inp, out, rate = c.decoder_dim // 2**i, c.decoder_dim // 2 ** (i + 1), c.upsample_rates[i]
        self.block = nn.ModuleList([SnakeBeta(inp), CausalTransConv(inp, out, 2 * rate, rate), *[ResUnit(out, d) for d in (1, 3, 9)]])

    def forward(self, x):
        for b in self.block:
            x = b(x)
        return x


class LayerScale(nn.Module):
    def __init__(self, ch, init):
        super().__init__()
        self.scale = nn.Parameter(torch.full((ch,), init))

    def forward(self, x):
        return self.scale * x


class CodecAttention(nn.Module):
    def __init__(self, c: CodecConfig):
        super().__init__()
        self.heads, self.kv_heads, self.head_dim = c.heads, c.kv_heads, c.head_dim
        self.q_proj = nn.Linear(c.hidden, c.heads * c.head_dim, bias=False)
        self.k_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.v_proj = nn.Linear(c.hidden, c.kv_heads * c.head_dim, bias=False)
        self.o_proj = nn.Linear(c.heads * c.head_dim, c.hidden, bias=False)

    def forward(self, x, cos, sin, mask):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.heads != self.kv_heads)
        return self.o_proj(out.transpose(1, 2).reshape(b, t, -1))


class CodecLayer(nn.Module):
    def __init__(self, c: CodecConfig):
        super().__init__()
        self.self_attn = CodecAttention(c)
        self.mlp = MLP(c.hidden, c.intermediate)
        self.input_layernorm = RMSNorm(c.hidden, c.eps)
        self.post_attention_layernorm = RMSNorm(c.hidden, c.eps)
        self.self_attn_layer_scale = LayerScale(c.hidden, c.layer_scale)
        self.mlp_layer_scale = LayerScale(c.hidden, c.layer_scale)

    def forward(self, x, cos, sin, mask):
        x = x + self.self_attn_layer_scale(self.self_attn(self.input_layernorm(x), cos, sin, mask))
        return x + self.mlp_layer_scale(self.mlp(self.post_attention_layernorm(x)))


class PreTransformer(nn.Module):
    """8 layers, sliding-window causal attention (a query sees the last `sliding_window` frames, itself included)."""

    def __init__(self, c: CodecConfig):
        super().__init__()
        self.cfg = c
        self.layers = nn.ModuleList([CodecLayer(c) for _ in range(c.layers)])
        self.norm = RMSNorm(c.hidden, c.eps)
        self.input_proj = nn.Linear(c.latent_dim, c.hidden)
        self.output_proj = nn.Linear(c.hidden, c.latent_dim)

    def forward(self, x):
        h = self.input_proj(x)
        t = h.shape[1]
        pos = torch.arange(t, device=h.device)
        cos, sin = rope_tables(pos, self.cfg.head_dim, self.cfg.rope_theta, h.dtype)
        i, j = pos[:, None], pos[None, :]
        mask = (j <= i) & (j > i - self.cfg.sliding_window)
        for layer in self.layers:
            h = layer(h, cos, sin, mask)
        return self.output_proj(self.norm(h))


class Codebook(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self.cluster_usage = nn.Parameter(torch.ones(size))
        self.embedding_sum = nn.Parameter(torch.zeros(size, dim))

    def decode(self, codes):
        return F.embedding(codes, self.embedding_sum / self.cluster_usage.clamp(min=1e-5)[:, None])


class VQLayer(nn.Module):
    def __init__(self, size, dim):
        super().__init__()
        self._codebook = Codebook(size, dim)


class RVQ(nn.Module):
    def __init__(self, n_q, dim, size, io_dim):
        super().__init__()
        self.input_proj = nn.Conv1d(io_dim, dim, 1, bias=False)  # encoder side only; kept so the checkpoint loads strictly
        self.output_proj = nn.Conv1d(dim, io_dim, 1, bias=False)
        self.vq = nn.Module()
        self.vq.layers = nn.ModuleList([VQLayer(size, dim) for _ in range(n_q)])

    def decode(self, codes: torch.Tensor) -> torch.Tensor:  # [B, n_q, T] -> [B, io_dim, T]
        q = sum(layer._codebook.decode(codes[:, k]) for k, layer in enumerate(self.vq.layers)).transpose(1, 2)
        return self.output_proj(q)


class SplitRVQ(nn.Module):
    def __init__(self, c: CodecConfig):
        super().__init__()
        dim = c.codebook_dim // 2
        self.n_semantic = c.semantic_quantizers
        self.rvq_first = RVQ(c.semantic_quantizers, dim, c.codebook_size, c.codebook_dim)
        self.rvq_rest = RVQ(c.num_quantizers - c.semantic_quantizers, dim, c.codebook_size, c.codebook_dim)

    def decode(self, codes):
        out = self.rvq_first.decode(codes[:, : self.n_semantic])
        if codes.shape[1] > self.n_semantic:
            out = out + self.rvq_rest.decode(codes[:, self.n_semantic :])
        return out


class SpeechDecoder(nn.Module):
    """Codes [B, 16, T] -> waveform [B, 1, T * 1920] at 24 kHz."""

    def __init__(self, c: CodecConfig):
        super().__init__()
        self.cfg = c
        self.quantizer = SplitRVQ(c)
        self.pre_conv = CausalConv(c.codebook_dim, c.latent_dim, 3)
        self.pre_transformer = PreTransformer(c)
        self.upsample = nn.ModuleList([nn.ModuleList([CausalTransConv(c.latent_dim, c.latent_dim, f, f), ConvNeXt(c.latent_dim)])
                                       for f in c.upsampling_ratios])
        layers: list[nn.Module] = [CausalConv(c.latent_dim, c.decoder_dim, 7)]
        layers += [DecoderBlock(c, i) for i in range(len(c.upsample_rates))]
        last = c.decoder_dim // 2 ** len(c.upsample_rates)
        layers += [SnakeBeta(last), CausalConv(last, 1, 7)]
        self.decoder = nn.ModuleList(layers)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        h = self.pre_conv(self.quantizer.decode(codes)).transpose(1, 2)
        h = self.pre_transformer(h).permute(0, 2, 1)
        for blocks in self.upsample:
            for b in blocks:
                h = b(h)
        for b in self.decoder:
            h = b(h)
        return h.clamp(-1, 1)

    @torch.inference_mode()
    def chunked(self, codes: torch.Tensor, chunk: int = 300, left: int = 25) -> torch.Tensor:
        """Upstream's decode: 300-frame windows, each with up to 25 frames of left context."""
        hop, outs, start, total = self.cfg.hop, [], 0, codes.shape[-1]
        while start < total:
            end = min(start + chunk, total)
            ctx = left if start - left > 0 else start
            wav = self(codes[..., start - ctx : end])
            outs.append(wav[..., ctx * hop :])
            start = end
        return torch.cat(outs, dim=-1)
