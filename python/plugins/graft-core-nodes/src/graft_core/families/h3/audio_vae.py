"""MiniMax H3 audio VAE: 32 kHz waveform in and out, 40 latents per second, 32 channels per stereo channel.

A DAC-style strided encoder (Snake activations, rates 2 4 4 5 5 = 800 samples per latent), a causal-attention projection
to the 32-channel latent with separate mean / log-std heads (the mean is used), and a BigVGAN decoder (anti-aliased
SnakeBeta, upsampling 5 5 2 2 2 2 2). The network is mono: each stereo channel is encoded with the same weights. Graft
carries the pair channel-major as one `[B, 64, L]` latent (channels 0-31 left, 32-63 right), each half normalised with
the 32 per-channel statistics of the file; the DiT's audio rows are the same order (all left rows, then all right).

Ported from diffusers `autoencoder_kl_minimax_h3_audio.py` and the MiniMax H3 modular pipeline (Apache-2.0, Copyright The
MiniMax authors and The HuggingFace Team; configs/minimax_h3/SOURCE.md). The published file stores plain convolution
weights (weight norm folded), the Kaiser low-pass filters as buffers and the latent statistics in its metadata.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import graft as g
import torch
import torch.nn.functional as F
from torch import nn

from graft_core.components.attention import attention
from graft_core.families.h3.video_vae import assign, file_stats, read_state

VAE_ID = "h3_audio"
LOADER = "graft_core.h3_audio_vae"
SAMPLE_RATE = 32000
ENCODER_RATES = (2, 4, 4, 5, 5)
DECODER_RATES = (5, 5, 2, 2, 2, 2, 2)
HOP = math.prod(ENCODER_RATES)  # 800 samples per latent -> 40 latents/s
RESBLOCK_KERNELS = (3, 7, 11)
RESBLOCK_DILATIONS = (1, 3, 5)
HEADS = 8
STEREO = 2
META_KEY = "minimax_h3_audio_vae"

LATENTS_MEAN = (-0.020211687488382354, 0.3876466479950502, -0.04398279799186767, -0.28591514936373, 0.08179686214561671,
                -0.35782641352446604, 0.040623809960919084, -0.01552534501956604, -0.223362481667332, 0.1821006842509091,
                0.2941778783780663, -0.07901167601970885, -0.056815072777201, -0.3699028221860095, -0.31616315591624855,
                0.5905951377425391, -0.052139568068853864, 0.013673160263486295, -0.03691647864630577, 0.09732660653298163,
                -0.3394662328788498, -0.30685677538541667, -0.24504598907458763, -0.034698524462007344, 0.02868032184767538,
                -0.21217779266454084, -0.1678263169941987, 0.3221287889040614, -0.1223055851554907, 0.4356604928128464,
                -0.0502599202236253, 0.3979258376211797)
LATENTS_STD = (1.6895524230479284, 2.76263727217653, 1.7945344281264435, 1.6801681847309828, 1.6390226546605453,
               2.7788298348882177, 1.7659090095747236, 1.6199757612137327, 2.6336525640336896, 1.8539356672817833,
               2.5056497896915633, 1.811019237886178, 1.9579657790720237, 1.6685498243529284, 1.4922469314453364,
               3.298670198067373, 1.9491804496832168, 1.8720003270431442, 1.8334080103291832, 1.6488070416529093,
               1.6176957696319716, 1.9131449234774398, 1.5695245398428617, 1.6943659940415912, 1.8318420762504692,
               1.5540637421583379, 1.9344930328968526, 1.599198216109855, 1.718045989838149, 1.6307219190837705,
               1.8661226051202384, 1.5613768203168363)


def kaiser_sinc_filter1d(cutoff: float, half_width: float, kernel_size: int) -> torch.Tensor:
    """Kaiser-windowed sinc low-pass `[1, 1, K]` (alias-free-torch arithmetic; the file stores the same values)."""
    half = kernel_size // 2
    attenuation = 2.285 * (half - 1) * math.pi * (4 * half_width) + 7.95
    if attenuation > 50.0:
        beta = 0.1102 * (attenuation - 8.7)
    elif attenuation >= 21.0:
        beta = 0.5842 * (attenuation - 21) ** 0.4 + 0.07886 * (attenuation - 21.0)
    else:
        beta = 0.0
    window = torch.kaiser_window(kernel_size, beta=beta, periodic=False)
    time = (torch.arange(-half, half) + 0.5) if kernel_size % 2 == 0 else (torch.arange(kernel_size) - half)
    filt = 2 * cutoff * window * torch.sinc(2 * cutoff * time)
    return (filt / filt.sum()).view(1, 1, kernel_size)


class Snake(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.ones(1, ch, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + (self.alpha + 1e-9).reciprocal() * torch.sin(self.alpha * x).pow(2)


class SnakeBeta(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(ch))
        self.beta = nn.Parameter(torch.zeros(ch))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha, beta = self.alpha.exp()[None, :, None], self.beta.exp()[None, :, None]
        return x + (beta + 1e-9).reciprocal() * torch.sin(alpha * x).pow(2)


class LowPass(nn.Module):
    def __init__(self, cutoff: float, half_width: float, stride: int, kernel: int):
        super().__init__()
        self.pad_left, self.pad_right, self.stride = kernel // 2 - int(kernel % 2 == 0), kernel // 2, stride
        self.register_buffer("filter", kaiser_sinc_filter1d(cutoff, half_width, kernel))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        return F.conv1d(F.pad(x, (self.pad_left, self.pad_right), mode="replicate"), self.filter.expand(c, -1, -1), stride=self.stride, groups=c)


class UpSample(nn.Module):
    def __init__(self, ratio: int, kernel: int):
        super().__init__()
        self.ratio = ratio
        self.pad = kernel // ratio - 1
        self.pad_left = self.pad * ratio + (kernel - ratio) // 2
        self.pad_right = self.pad * ratio + (kernel - ratio + 1) // 2
        self.register_buffer("filter", kaiser_sinc_filter1d(0.5 / ratio, 0.6 / ratio, kernel))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        c = x.shape[1]
        x = self.ratio * F.conv_transpose1d(F.pad(x, (self.pad, self.pad), mode="replicate"), self.filter.expand(c, -1, -1), stride=self.ratio,
                                            groups=c)
        return x[..., self.pad_left:-self.pad_right]


class DownSample(nn.Module):
    def __init__(self, ratio: int, kernel: int):
        super().__init__()
        self.lowpass = LowPass(0.5 / ratio, 0.6 / ratio, ratio, kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lowpass(x)


class Activation1d(nn.Module):
    """Upsample x2, activation, downsample x2 (BigVGAN's alias-free activation)."""

    def __init__(self, act: nn.Module, ratio: int = 2, kernel: int = 12):
        super().__init__()
        self.act, self.upsample, self.downsample = act, UpSample(ratio, kernel), DownSample(ratio, kernel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(self.act(self.upsample(x)))


class ResidualUnit(nn.Module):
    def __init__(self, dim: int, dilation: int):
        super().__init__()
        self.block = nn.Sequential(Snake(dim), nn.Conv1d(dim, dim, 7, dilation=dilation, padding=3 * dilation), Snake(dim), nn.Conv1d(dim, dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.block(x)
        pad = (x.shape[-1] - y.shape[-1]) // 2
        return (x[..., pad:-pad] if pad > 0 else x) + y


class EncoderBlock(nn.Module):
    def __init__(self, dim: int, stride: int):
        super().__init__()
        self.block = nn.Sequential(ResidualUnit(dim // 2, 1), ResidualUnit(dim // 2, 3), ResidualUnit(dim // 2, 9), Snake(dim // 2),
                                   nn.Conv1d(dim // 2, dim, 2 * stride, stride=stride, padding=math.ceil(stride / 2)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Encoder(nn.Module):
    def __init__(self, width: int, latent_dim: int):
        super().__init__()
        layers: list[nn.Module] = [nn.Conv1d(1, width, 7, padding=3)]
        for stride in ENCODER_RATES:
            width *= 2
            layers.append(EncoderBlock(width, stride))
        layers += [Snake(width), nn.Conv1d(width, latent_dim, 3, padding=1)]
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class GeGluMlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w0, self.w1, self.w2 = nn.Linear(dim, hidden), nn.Linear(dim, hidden), nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm(x)
        return self.w2(F.gelu(self.w0(x), approximate="tanh") * self.w1(x))


class CausalAttention(nn.Module):
    """Causal attention whose heads are mean-pooled away and whose head width is average-pooled down to `out_dim`."""

    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.out_dim = out_dim
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim))
        self.v_bias = nn.Parameter(torch.zeros(dim))
        self.register_buffer("zero_k_bias", torch.zeros(dim))
        self.proj = nn.Linear(out_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        qkv = F.linear(x, self.qkv.weight, torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)))
        q, k, v = qkv.view(b, s, 3, HEADS, -1).unbind(2)
        out = attention(q, k, v, causal=True, layout="bshd").mean(dim=2)
        return self.proj(F.adaptive_avg_pool1d(out, self.out_dim))


class AttnProjection(nn.Module):
    def __init__(self, dim: int, out_dim: int):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(dim), CausalAttention(dim, out_dim)
        self.proj, self.norm3 = nn.Linear(dim, out_dim), nn.LayerNorm(dim)
        self.norm2, self.mlp = nn.LayerNorm(out_dim), GeGluMlp(out_dim, 2 * out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(self.norm3(x)) + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class AMPBlock(nn.Module):
    def __init__(self, ch: int, kernel: int):
        super().__init__()
        self.convs1 = nn.ModuleList([nn.Conv1d(ch, ch, kernel, dilation=d, padding=(kernel * d - d) // 2) for d in RESBLOCK_DILATIONS])
        self.convs2 = nn.ModuleList([nn.Conv1d(ch, ch, kernel, padding=(kernel - 1) // 2) for _ in RESBLOCK_DILATIONS])
        self.activations = nn.ModuleList([Activation1d(SnakeBeta(ch)) for _ in range(2 * len(RESBLOCK_DILATIONS))])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for c1, c2, a1, a2 in zip(self.convs1, self.convs2, self.activations[::2], self.activations[1::2]):
            x = x + c2(a2(c1(a1(x))))
        return x


class BigVGAN(nn.Module):
    def __init__(self, latent_dim: int, width: int, kernels: tuple[int, ...]):
        super().__init__()
        self.conv_pre = nn.Conv1d(latent_dim, width, 7, padding=3)
        self.ups = nn.ModuleList([nn.ModuleList([nn.ConvTranspose1d(width >> i, width >> (i + 1), k, r, padding=(k - r) // 2)])
                                  for i, (r, k) in enumerate(zip(DECODER_RATES, kernels))])
        self.resblocks = nn.ModuleList([AMPBlock(width >> (i + 1), k) for i in range(len(DECODER_RATES)) for k in RESBLOCK_KERNELS])
        last = width >> len(DECODER_RATES)
        self.activation_post = Activation1d(SnakeBeta(last))
        self.conv_post = nn.Conv1d(last, 1, 7, padding=3, bias=False)

    def forward(self, x: torch.Tensor, check: Callable[[], None] | None = None) -> torch.Tensor:
        x = self.conv_pre(x)
        n = len(RESBLOCK_KERNELS)
        for i, up in enumerate(self.ups):
            x = up[0](x)
            x = sum(self.resblocks[i * n + j](x) for j in range(n)) / n
            if check is not None:
                check()
        return self.conv_post(self.activation_post(x)).clamp(-1.0, 1.0)


class H3AudioVAE(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        latent_dim, channels = cfg["latent_dim"], cfg["latent_channels"]
        self.encoder = Encoder(cfg["encoder_dim"], latent_dim)
        self.pre_block = AttnProjection(latent_dim, channels)
        self.mean_proj = nn.Conv1d(channels, channels, 1)
        self.logs_proj = nn.Conv1d(channels, channels, 1)
        self.dec_in_proj = nn.Conv1d(channels, latent_dim, 1)
        self.decoder = BigVGAN(latent_dim, cfg["decoder_dim"], cfg["decoder_kernels"])
        self.register_buffer("latents_mean", torch.tensor(LATENTS_MEAN[:channels]))
        self.register_buffer("latents_std", torch.tensor(LATENTS_STD[:channels]))

    def mono_encode(self, wave: torch.Tensor) -> torch.Tensor:
        """`[N, 1, S]` -> posterior mean `[N, C, ceil(S / 800)]` (right-padded to whole hops)."""
        pad = (-wave.shape[-1]) % HOP
        h = self.encoder(F.pad(wave, (0, pad)) if pad else wave)
        h = self.pre_block(h.transpose(1, 2)).transpose(1, 2)
        return self.mean_proj(h)

    def mono_decode(self, z: torch.Tensor, check=None) -> torch.Tensor:
        """`[N, C, L]` -> `[N, 1, L * 800]` in -1..1."""
        return self.decoder(self.dec_in_proj(z), check)


def config(shapes: dict[str, tuple[int, ...]]) -> dict:
    ups = sorted({int(k.split(".")[2]) for k in shapes if k.startswith("decoder.ups.")})
    if len(ups) != len(DECODER_RATES):
        raise ValueError(f"the decoder has {len(ups)} upsamplers, the MiniMax H3 audio decoder {len(DECODER_RATES)}")
    return {"encoder_dim": shapes["encoder.block.0.weight"][0], "latent_dim": shapes["dec_in_proj.weight"][0],
            "latent_channels": shapes["mean_proj.weight"][0], "decoder_dim": shapes["decoder.conv_pre.weight"][0],
            "decoder_kernels": tuple(shapes[f"decoder.ups.{i}.0.weight"][2] for i in ups)}


def detect(shapes: dict[str, tuple[int, ...]]) -> dict[str, Any] | None:
    if not all(k in shapes for k in ("pre_block.attn.qkv.weight", "mean_proj.weight", "dec_in_proj.weight", "decoder.conv_pre.weight")):
        return None
    cfg = config(shapes)
    return {"arch": "h3", "latent_channels": STEREO * cfg["latent_channels"], "can_encode": True, "sample_rate": SAMPLE_RATE,
            "audio_channels": STEREO, "label": "MiniMax H3 audio VAE (stereo, 32 kHz)"}


def _stats(module: H3AudioVAE):
    return module.latents_mean.view(1, -1, 1), module.latents_std.view(1, -1, 1)


def encode(module: H3AudioVAE, waveform: torch.Tensor, *, sample_rate: int | None = None, check: Callable | None = None,
           **_: Any) -> torch.Tensor:
    """Waveform `[B, C, S]` in -1..1 (mono is upmixed, as upstream) -> normalised latents `[B, 64, ceil(S / 800)]`.
    A waveform at another rate is resampled to 32 kHz first."""
    dev = module.mean_proj.weight.device
    wave = waveform.to(dev, torch.float32)
    if wave.ndim == 2:
        wave = wave.unsqueeze(0)
    if wave.shape[1] == 1:
        wave = wave.expand(-1, STEREO, -1)
    if wave.shape[1] != STEREO:
        raise g.UserError(f"the MiniMax H3 audio VAE takes mono or stereo audio, got {wave.shape[1]} channels")
    if sample_rate and int(sample_rate) != SAMPLE_RATE:
        from graft_core.audio.dsp import resample

        wave = resample(wave, int(sample_rate), SAMPLE_RATE)
    mean, std = _stats(module)
    out = []
    for item in wave.split(1):  # one clip at a time: [2, 1, S], both channels through the same mono network
        z = module.mono_encode(item.reshape(STEREO, 1, -1))
        out.append(((z - mean) / std).reshape(1, -1, z.shape[-1]))
        if check is not None:
            check()
    return torch.cat(out)


def decode(module: H3AudioVAE, samples: torch.Tensor, *, check: Callable | None = None, **_: Any) -> torch.Tensor:
    """Normalised latents `[B, 64, L]` -> stereo waveform `[B, 2, L * 800]` at 32 kHz in -1..1."""
    dev = module.dec_in_proj.weight.device
    mean, std = _stats(module)
    c = module.mean_proj.out_channels
    out = []
    for z in samples.to(dev, torch.float32).split(1):
        z = z.reshape(STEREO, c, -1) * std + mean
        out.append(module.mono_decode(z, check).reshape(1, STEREO, -1))
    return torch.cat(out)


@g.model_loader(LOADER)
def load(descriptor: dict[str, Any]) -> H3AudioVAE:
    """Always float32: the DAC / BigVGAN stack degrades audibly in bf16 (about 20 dB quieter decodes upstream)."""
    state, meta = read_state(descriptor["path"])
    cfg = config({k: tuple(v.shape) for k, v in state.items()})
    with torch.device("meta"):
        module = H3AudioVAE(cfg)
    module = assign(module, state, torch.float32, name=descriptor.get("name", "VAE"))
    stats = file_stats(meta, META_KEY)
    mean, std = stats if stats else (LATENTS_MEAN, LATENTS_STD)
    module.latents_mean = torch.tensor(mean[:cfg["latent_channels"]], dtype=torch.float32)
    module.latents_std = torch.tensor(std[:cfg["latent_channels"]], dtype=torch.float32)
    return module.eval().requires_grad_(False)
