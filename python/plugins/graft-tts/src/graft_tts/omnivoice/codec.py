"""Boson's Higgs Audio v2 tokenizer (24 kHz speech <-> 8 codebooks at 25 frames per second), the codec OmniVoice's tokens are made with.
The same networks as transformers' HiggsAudioV2TokenizerModel (Apache-2.0), written here because that file imports torchaudio, which Graft
does not ship: DAC's encoder and decoder and the HuBERT of transformers, the semantic encoder and the residual quantiser rewritten on plain
torch; the resampling is core's (the same sinc kernel as torchaudio's). Parameter names match the tokenizer's model.safetensors.
The weights are under Boson's Higgs Audio 2 Community License (see SOURCE.md)."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn

from .config import OmniVoiceError

# Tensors of the checkpoint the encoder and the decoder do not use (the semantic decoder, a projection that only trains, the codebook
# statistics of training).
UNUSED = ("decoder_semantic.", "fc1.")
UNUSED_SUFFIX = (".codebook.cluster_size", ".codebook.embed_avg", ".codebook.inited")


class ResidualUnit(nn.Module):
    def __init__(self, cfg, channels: int, dilation: int):
        super().__init__()
        self.activation = nn.ELU()
        self.conv1 = nn.Conv1d(channels, channels, cfg.unit_kernel_size, padding=((cfg.unit_kernel_size - 1) // 2) * dilation, dilation=dilation, bias=False)
        self.conv2 = nn.Conv1d(channels, channels, 1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.conv2(self.activation(self.conv1(self.activation(x))))


class SemanticBlock(nn.Module):
    def __init__(self, cfg, channels_in: int, channels_out: int, stride: int):
        super().__init__()
        self.res_units = nn.ModuleList([ResidualUnit(cfg, channels_in, d) for d in cfg.block_dilations])
        kernel = 3 if stride == 1 else 2 * stride
        self.conv = nn.Conv1d(channels_in, channels_out, kernel, stride=stride, padding=(kernel - 1) // 2, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for unit in self.res_units:
            x = unit(x)
        return self.conv(x)


class SemanticEncoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        hidden = cfg.semantic_hidden_size
        self.conv = nn.Conv1d(hidden, hidden, cfg.kernel_size, 1, cfg.kernel_size // 2, bias=False)
        blocks, channels = [], hidden
        for ratio, stride in zip(cfg.channel_ratios, cfg.strides):
            out = int(hidden * ratio)
            blocks.append(SemanticBlock(cfg, channels, out, stride))
            channels = out
        self.conv_blocks = nn.ModuleList(blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv(x)
        for block in self.conv_blocks:
            x = block(x)
        return x


class Codebook(nn.Module):
    def __init__(self, size: int, dim: int):
        super().__init__()
        self.embed = nn.Buffer(torch.zeros(size, dim))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        flat = x.reshape(-1, x.shape[-1])
        embed = self.embed.t()
        dist = -(flat.pow(2).sum(1, keepdim=True) - 2 * flat @ embed + embed.pow(2).sum(0, keepdim=True))
        return dist.max(dim=-1).indices.view(*x.shape[:-1])

    def decode(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids, self.embed)


class Quantizer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.codebook = Codebook(cfg.codebook_size, cfg.codebook_dim)
        self.project_in = nn.Linear(cfg.hidden_size, cfg.codebook_dim)
        self.project_out = nn.Linear(cfg.codebook_dim, cfg.hidden_size)

    def encode(self, x: torch.Tensor) -> torch.Tensor:  # [B, H, T] -> [B, T]
        return self.codebook.encode(self.project_in(x.permute(0, 2, 1)))

    def decode(self, ids: torch.Tensor) -> torch.Tensor:  # [B, T] -> [B, H, T]
        return self.project_out(self.codebook.decode(ids)).permute(0, 2, 1)


class ResidualQuantizer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.quantizers = nn.ModuleList([Quantizer(cfg) for _ in range(cfg.num_quantizers)])

    def encode(self, x: torch.Tensor) -> torch.Tensor:  # [B, H, T] -> [Q, B, T]
        ids = []
        for q in self.quantizers:
            i = q.encode(x)
            x = x - q.decode(i)
            ids.append(i)
        return torch.stack(ids)

    def decode(self, codes: torch.Tensor) -> torch.Tensor:  # [Q, B, T] -> [B, H, T]
        return sum(self.quantizers[i].decode(ids) for i, ids in enumerate(codes))


def conv_length(length: int, convs) -> int:
    for c in convs:
        length = (length + 2 * c.padding[0] - c.dilation[0] * (c.kernel_size[0] - 1) - 1) // c.stride[0] + 1
    return length


class HiggsCodec(nn.Module):
    """Speech waveform [B, 1, S] at `sample_rate` <-> codes [B, codebooks, S / hop_length]."""

    def __init__(self, cfg):
        super().__init__()
        from transformers import HubertModel
        from transformers.models.dac.modeling_dac import DacDecoder, DacEncoder

        self.cfg = cfg
        acoustic = cfg.acoustic_model_config
        self.pad = cfg.hop_length // 2
        self.acoustic_encoder, self.acoustic_decoder = DacEncoder(acoustic), DacDecoder(acoustic)
        for m in self.acoustic_decoder.modules():  # Higgs' DAC: odd strides add one output sample, and no tanh at the end
            if isinstance(m, nn.ConvTranspose1d):
                m.output_padding = (m.stride[0] % 2,)
        self.acoustic_decoder.tanh = nn.Identity()
        self.encoder_semantic = SemanticEncoder(cfg)
        self.semantic_model = HubertModel(cfg.semantic_model_config).eval()
        self.fc = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.fc2 = nn.Linear(cfg.hidden_size, acoustic.hidden_size)
        self.quantizer = ResidualQuantizer(cfg)
        self._encoder_convs = [m for m in self.acoustic_encoder.modules() if isinstance(m, nn.Conv1d)]

    @property
    def sample_rate(self) -> int:
        return self.cfg.sample_rate

    @property
    def frame_rate(self) -> int:
        return self.cfg.frame_rate

    def semantic_features(self, x: torch.Tensor) -> torch.Tensor:
        from graft_core.toolkit.audio import resample_sinc as resample

        if self.cfg.sample_rate != self.cfg.semantic_sample_rate:
            x = resample(x, self.cfg.sample_rate, self.cfg.semantic_sample_rate)
        x = F.pad(x[:, 0, :], (160, 160))
        hidden = self.semantic_model(x, output_hidden_states=True).hidden_states
        feats = torch.stack(list(hidden), dim=1).mean(dim=1)
        factor = self.cfg.semantic_downsample_factor
        return feats[:, ::factor, :] if factor > 1 else feats

    @torch.inference_mode()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Mono waveform [B, 1, S] -> codes [B, Q, T] (all the codebooks the highest bandwidth has)."""
        semantic = self.encoder_semantic(self.semantic_features(x).transpose(1, 2))
        if conv_length(x.shape[2], self._encoder_convs) != semantic.shape[2]:
            x = F.pad(x, (self.pad, self.pad))
        acoustic = self.acoustic_encoder(x)
        emb = self.fc(torch.cat([acoustic, semantic], dim=1).transpose(1, 2)).transpose(1, 2)
        return self.quantizer.encode(emb).transpose(0, 1)

    @torch.inference_mode()
    def decode(self, codes: torch.Tensor) -> torch.Tensor:
        """Codes [B, Q, T] -> waveform [B, 1, S]."""
        q = self.quantizer.decode(codes.transpose(0, 1))
        return self.acoustic_decoder(self.fc2(q.transpose(1, 2)).transpose(1, 2))


def read_config(folder: Path):
    from transformers.models.higgs_audio_v2_tokenizer.configuration_higgs_audio_v2_tokenizer import HiggsAudioV2TokenizerConfig

    try:
        return HiggsAudioV2TokenizerConfig.from_pretrained(str(folder))
    except Exception as exc:
        raise OmniVoiceError(f"cannot read the audio tokenizer's config.json in {folder.name} ({type(exc).__name__}: {str(exc)[:120]})") from None


def build_codec(cfg, *, meta: bool = True) -> HiggsCodec:
    with torch.device("meta" if meta else "cpu"):
        return HiggsCodec(cfg)


def load_codec(folder: Path) -> HiggsCodec:
    """The tokenizer in float32 from its folder (config.json, model.safetensors)."""
    folder = Path(folder)
    for f in ("config.json", "model.safetensors"):
        if not (folder / f).is_file():
            raise OmniVoiceError(f"the audio tokenizer folder {folder.name} has no {f}")
    codec = build_codec(read_config(folder))
    state = {k: v.float() for k, v in load_file(str(folder / "model.safetensors")).items()
             if not k.startswith(UNUSED) and not k.endswith(UNUSED_SUFFIX)}
    result = codec.load_state_dict(state, strict=False, assign=True)
    if result.missing_keys or result.unexpected_keys:
        raise OmniVoiceError(f"audio tokenizer: {len(result.missing_keys)} missing and {len(result.unexpected_keys)} unexpected tensors "
                             f"(first: {(result.missing_keys + result.unexpected_keys)[:3]})")
    return codec.eval().requires_grad_(False)
