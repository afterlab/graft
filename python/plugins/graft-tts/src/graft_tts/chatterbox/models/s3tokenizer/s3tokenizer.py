"""S3 speech tokenizer v2 (25 tokens per second, 3^8 FSQ codebook), inference only.

The encoder is the s3tokenizer package's `S3TokenizerV2` (Apache-2.0, LICENSE-s3tokenizer at the pack root), reduced to the
single-window path (references are cut to 6 s or 10 s, well under its 30 s window) with the same parameter names, so the
checkpoint's `tokenizer.*` keys load unchanged. The log-mel front end follows Chatterbox's own subclass."""

from typing import List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ...audio import mel_filters

# Sampling rate of the inputs to S3TokenizerV2
S3_SR = 16_000
S3_HOP = 160  # 100 frames/sec
S3_TOKEN_HOP = 640  # 25 tokens/sec
S3_TOKEN_RATE = 25
SPEECH_VOCAB_SIZE = 6561

N_MELS, N_STATE, N_HEAD, N_LAYER = 128, 1280, 20, 6


def _non_pad_mask(lengths: torch.Tensor, max_len: int) -> torch.Tensor:
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


def _rotary(dim: int, end: int, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2)[: dim // 2].float() / dim))
    ang = torch.outer(torch.arange(end).float(), freqs)
    return torch.cat((ang.cos(), ang.cos()), dim=-1), torch.cat((ang.sin(), ang.sin()), dim=-1)


def _apply_rotary(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1]
    rot = torch.cat((-x[..., d // 2:], x[..., : d // 2]), dim=-1)
    return x * cos[None, :, None, :].to(x.dtype) + rot * sin[None, :, None, :].to(x.dtype)


class FSMNAttention(nn.Module):
    def __init__(self, n_state: int, n_head: int, kernel_size: int = 31):
        super().__init__()
        self.n_head = n_head
        self.query = nn.Linear(n_state, n_state)
        self.key = nn.Linear(n_state, n_state, bias=False)
        self.value = nn.Linear(n_state, n_state)
        self.out = nn.Linear(n_state, n_state)
        self.fsmn_block = nn.Conv1d(n_state, n_state, kernel_size, stride=1, padding=0, groups=n_state, bias=False)
        self.left = (kernel_size - 1) // 2
        self.right = kernel_size - 1 - self.left

    def forward(self, x, bias, mask_pad, cos, sin):
        b, t, d = x.shape
        q, k, v = self.query(x), self.key(x), self.value(x)
        q, k, v = (a.view(b, t, self.n_head, -1) for a in (q, k, v))
        q, k = _apply_rotary(q, cos, sin), _apply_rotary(k, cos, sin)
        # FSMN memory on the values, masked at the padding
        mem_in = v.reshape(b, t, -1) * mask_pad
        mem = self.fsmn_block(F.pad(mem_in.transpose(1, 2), (self.left, self.right))).transpose(1, 2)
        mem = (mem + mem_in) * mask_pad
        q, k, v = (a.permute(0, 2, 1, 3) for a in (q, k, v))
        scale = (d // self.n_head) ** -0.25
        qk = (q * scale) @ (k.transpose(-1, -2) * scale) + bias
        w = torch.softmax(qk.float(), dim=-1).to(q.dtype)
        o = (w @ v).permute(0, 2, 1, 3).flatten(start_dim=2)
        return self.out(o) + mem


class ResidualBlock(nn.Module):
    def __init__(self, n_state: int, n_head: int):
        super().__init__()
        self.attn = FSMNAttention(n_state, n_head)
        self.attn_ln = nn.LayerNorm(n_state, eps=1e-5)
        self.mlp = nn.Sequential(nn.Linear(n_state, n_state * 4), nn.GELU(), nn.Linear(n_state * 4, n_state))
        self.mlp_ln = nn.LayerNorm(n_state)

    def forward(self, x, bias, mask_pad, cos, sin):
        x = x + self.attn(self.attn_ln(x), bias, mask_pad, cos, sin)
        return x + self.mlp(self.mlp_ln(x))


class AudioEncoderV2(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv1d(N_MELS, N_STATE, kernel_size=3, stride=2, padding=1)
        self.conv2 = nn.Conv1d(N_STATE, N_STATE, kernel_size=3, stride=2, padding=1)
        self.blocks = nn.ModuleList([ResidualBlock(N_STATE, N_HEAD) for _ in range(N_LAYER)])
        cos, sin = _rotary(64, 1024 * 2)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, x: torch.Tensor, x_len: torch.Tensor):
        t = x.shape[-1]
        x = F.gelu(self.conv1(x * _non_pad_mask(x_len, t).unsqueeze(1)))
        x_len = (x_len + 2 - 2 - 1) // 2 + 1
        t1 = (t + 2 - 2 - 1) // 2 + 1
        x = F.gelu(self.conv2(x * _non_pad_mask(x_len, t1).unsqueeze(1)))
        x_len = (x_len + 2 - 2 - 1) // 2 + 1
        t2 = (t1 + 2 - 2 - 1) // 2 + 1
        mask = _non_pad_mask(x_len, t2).unsqueeze(1)
        x = x.permute(0, 2, 1)
        bias = ((1.0 - mask.to(x.dtype)) * -1.0e10).unsqueeze(1)
        mask_pad = mask.transpose(1, 2).to(x.dtype)
        cos, sin = self.rope_cos[: x.size(1)], self.rope_sin[: x.size(1)]
        for block in self.blocks:
            x = block(x, bias, mask_pad, cos.to(x.device), sin.to(x.device))
        return x, x_len


class FSQCodebook(nn.Module):
    def __init__(self, dim: int, level: int = 3):
        super().__init__()
        self.project_down = nn.Linear(dim, 8)
        self.level = level

    @torch.inference_mode()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        b, t = x.shape[:2]
        h = self.project_down(x.reshape(-1, x.shape[-1])).float().tanh() * 0.9990000128746033
        h = h.round() + 1
        powers = torch.pow(self.level, torch.arange(2 ** self.level, device=x.device, dtype=h.dtype))
        return torch.sum(h * powers.unsqueeze(0), dim=-1).reshape(b, t).int()


class FSQVectorQuantization(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self._codebook = FSQCodebook(dim, level=3)

    @torch.inference_mode()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self._codebook.encode(x)


class S3Tokenizer(nn.Module):
    """16 kHz waveform to speech tokens (25 per second)."""

    def __init__(self, name: str = "speech_tokenizer_v2_25hz"):
        super().__init__()
        self.name = name
        self.n_fft = 400
        self.encoder = AudioEncoderV2()
        self.quantizer = FSQVectorQuantization(N_STATE)
        # both are in the checkpoint's tokenizer.* keys (_mel_filters) or rebuilt (window)
        self.register_buffer("_mel_filters", mel_filters(S3_SR, self.n_fft, N_MELS, 0.0, S3_SR / 2).float())
        self.register_buffer("window", torch.hann_window(self.n_fft))

    @property
    def device(self):
        return next(self.parameters()).device

    def log_mel_spectrogram(self, audio: torch.Tensor) -> torch.Tensor:
        audio = audio.to(self.device)
        stft = torch.stft(audio, self.n_fft, S3_HOP, window=self.window.to(self.device), return_complex=True)
        magnitudes = stft[..., :-1].abs() ** 2
        mel_spec = self._mel_filters.to(self.device) @ magnitudes
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        log_spec = torch.maximum(log_spec, log_spec.max() - 8.0)
        return (log_spec + 4.0) / 4.0

    @torch.no_grad()
    def forward(self, wavs: List, max_len: int = None) -> Tuple[torch.Tensor, torch.LongTensor]:
        """wavs: list of 16 kHz waveforms (1-D arrays or tensors). Returns tokens [B, T'] and their lengths."""
        mels = []
        for wav in wavs:
            wav = torch.from_numpy(wav) if isinstance(wav, np.ndarray) else wav
            if wav.dim() == 1:
                wav = wav.unsqueeze(0)
            mel = self.log_mel_spectrogram(wav.float())
            if max_len is not None:
                mel = mel[..., : max_len * 4]  # 4 mel frames per token
            mels.append(mel.squeeze(0))
        lens = torch.tensor([m.size(1) for m in mels], dtype=torch.int32)
        padded = torch.nn.utils.rnn.pad_sequence([m.t() for m in mels], batch_first=True, padding_value=0).transpose(1, 2)
        hidden, code_len = self.encoder(padded, lens.to(self.device))
        code = self.quantizer.encode(hidden)
        return code.long().detach(), code_len.long().detach()
