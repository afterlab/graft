"""Tiny video decoders (TAEHV family by madebyollin, MIT) as preview decoders for video latents.

Only the decoder half is needed. The network is the published one: a clamp, three stages of three
memory blocks (each sees the previous frame's block input, zero for the first frame), a 2x nearest
spatial upsample, a temporal grow (a 1x1 conv that turns one frame into `stride` frames) and a conv,
then a conv to 3 x patch^2 channels that is pixel-shuffled when patch > 1. The decoder emits
prod(strides) frames per latent frame; the first prod(strides) - 1 are dropped, so one latent frame
decodes to exactly one picture frame.

Weights are looked up like the TAESD ones (`graft.model_folders()`: the folder itself and `vae_approx/`) as
`<name>.safetensors` or `<name>.pth` with the names `taew2_1`, `taew2_2`, `taeh3`, `taehv1_5`,
`taeltx2_3`. The shape of the network (latent channels, widths, temporal strides, patch size) is read
from the file; the spatial upsample pattern is not stored in the weights and defaults to three 2x steps.
A file that does not load strictly is refused and the preview falls back to the linear map. Nothing is
downloaded here. Latents are fed as the sampler holds them (no scale or shift undone). Checked for MiniMax H3 against the
family VAE: 32 dB for the first frame, 20 dB with the scale undone; UNCONFIRMED for the other families. A later
frame decoded alone, without the two before it, is too bright (16 dB).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from graft_worker import taesd

log = logging.getLogger("graft.preview")

# Architecture id (dotted ancestors resolve, wan22.ti2v -> wan22 -> wan) -> weight name.
FAMILY_WEIGHTS = {
    "wan21": "taew2_1",
    "wan": "taew2_1",
    "wan22": "taew2_2",
    "h3": "taeh3",
    "minimax_h3": "taeh3",
    "hunyuan_video15": "taehv1_5",
    "ltx2": "taeltx2_3",
    "ltx23": "taeltx2_3",
}
SUFFIXES = (".safetensors", ".pth")
# Widths, strides and patch are read from the file; this is the spatial 2x pattern of the three Upsample
# layers (not stored in weights).
SPACE_UP = (True, True, True)

_cache: dict[tuple[str, str], Any] = {}
_missing: dict[str, list[Path]] = {}  # as in taesd
failed: set[str] = set()


def weight_name(arch: str | None) -> str | None:
    while arch:
        if arch in FAMILY_WEIGHTS:
            return FAMILY_WEIGHTS[arch]
        arch = arch.rpartition(".")[0]
    return None


def find_weights(name: str, dirs: list[Path] | None = None) -> Path | None:
    for d in dirs if dirs is not None else taesd._search_dirs():
        for suffix in SUFFIXES:
            if (d / (name + suffix)).is_file():
                return d / (name + suffix)
    return None


def _build(torch: Any, widths: list[int], latent: int, strides: list[int], patch: int, space_up: tuple[bool, ...]) -> Any:
    nn = torch.nn

    class Clamp(nn.Module):
        def forward(self, x: Any) -> Any:
            return torch.tanh(x / 3) * 3

    class MemBlock(nn.Module):
        def __init__(self, n_in: int, n_out: int) -> None:
            super().__init__()
            conv = lambda a, b: nn.Conv2d(a, b, 3, padding=1)  # noqa: E731
            self.conv = nn.Sequential(conv(n_in * 2, n_out), nn.ReLU(), conv(n_out, n_out), nn.ReLU(), conv(n_out, n_out))
            self.skip = nn.Conv2d(n_in, n_out, 1, bias=False) if n_in != n_out else nn.Identity()
            self.act = nn.ReLU()

        def forward(self, x: Any, past: Any) -> Any:
            return self.act(self.conv(torch.cat([x, past], 1)) + self.skip(x))

    class TGrow(nn.Module):
        def __init__(self, n: int, stride: int) -> None:
            super().__init__()
            self.stride = stride
            self.conv = nn.Conv2d(n, n * stride, 1, bias=False)

        def forward(self, x: Any) -> Any:
            _, c, h, w = x.shape
            return self.conv(x).reshape(-1, c, h, w)

    layers: list[Any] = [Clamp(), nn.Conv2d(latent, widths[0], 3, padding=1), nn.ReLU()]
    for i in range(3):
        n = widths[i]
        layers += [MemBlock(n, n), MemBlock(n, n), MemBlock(n, n), nn.Upsample(scale_factor=2 if space_up[i] else 1), TGrow(n, strides[i])]
        layers.append(nn.Conv2d(n, widths[i + 1], 3, padding=1, bias=False))
    layers += [nn.ReLU(), nn.Conv2d(widths[3], 3 * patch * patch, 3, padding=1)]
    return nn.Sequential(*layers)


class Decoder:
    def __init__(self, torch: Any, state: dict[str, Any], space_up: tuple[bool, ...] = SPACE_UP) -> None:
        self.torch = torch
        w = lambda i: state[f"{i}.weight"]  # noqa: E731
        widths = [int(w(i).shape[0]) for i in (1, 8, 14, 20)]
        strides = [int(state[f"{i}.conv.weight"].shape[0] // state[f"{i}.conv.weight"].shape[1]) for i in (7, 13, 19)]
        patch = int(round((w(22).shape[0] // 3) ** 0.5))
        self.latent_channels = int(w(1).shape[1])
        self.strides = strides
        self.patch = patch
        self.net = _build(torch, widths, self.latent_channels, strides, patch, space_up)
        self.net.load_state_dict(state, strict=True)  # a mismatched file raises
        self.net = self.net.eval().requires_grad_(False)

    def to(self, device: Any) -> "Decoder":
        self.net = self.net.to(device)
        return self

    @property
    def device(self) -> Any:
        return next(self.net.parameters()).device

    def decode(self, latents: Any) -> Any:
        """[T, C, h, w] latent frames -> [F, 3, H, W] in 0..1 with F = 1 + (T - 1) * prod(strides)."""
        torch = self.torch
        x = latents.float().to(self.device)
        with torch.inference_mode():
            for layer in self.net:
                if layer.__class__.__name__ == "MemBlock":
                    past = torch.cat([torch.zeros_like(x[:1]), x[:-1]], 0)
                    x = layer(x, past)
                else:
                    x = layer(x)
            if self.patch > 1:
                x = torch.nn.functional.pixel_shuffle(x, self.patch)
        trim = 1
        for s in self.strides:
            trim *= s
        return x[trim - 1 :].clamp(0, 1)


def _load_state(path: Path) -> dict[str, Any]:
    state = taesd._load_state(path)
    if any(k.startswith("decoder.") for k in state):
        state = {k[len("decoder.") :]: v for k, v in state.items() if k.startswith("decoder.")}
    return state


def decoder_for(torch: Any, name: str, device: Any, path: Path | None = None) -> Decoder | None:
    """The decoder for weight `name` on `device`, or None (logged once) when no file is found."""
    key = (name, str(device))
    if key in _cache:
        return _cache[key]
    path = path or find_weights(name)
    if path is None:
        if _missing.get(name) != (dirs := taesd._search_dirs()):
            _missing[name] = dirs
            log.warning("no %s weights found in the model folders (vae_approx/): previews use the linear map", name)
        return None
    state = _load_state(path)
    if "1.weight" not in state or "22.weight" not in state:
        raise ValueError(f"{path.name} is not a TAEHV decoder")
    dec = Decoder(torch, state).to(device)
    _cache[key] = dec
    return dec


def first_frame(torch: Any, dec: Decoder, samples: Any) -> Any:
    """[B, C, T, h, w] latent -> float32 [H, W, 3] in 0..1: batch item 0, latent frame 0 (one picture frame)."""
    x = samples[0, :, 0:1].detach().movedim(0, 1)  # [1, C, h, w]
    return dec.decode(x)[0].movedim(0, -1).cpu()
