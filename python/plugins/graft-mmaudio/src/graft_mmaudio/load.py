"""Finding and reading the files of an MMAudio model, and building the modules from them.

An MMAudio model is the flow transformer (the file the node asks for) plus four companions that sit in the same folder:
the audio VAE, the vocoder, the Synchformer and the DFN5B CLIP. Every file is read weights-only; nothing is downloaded.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import graft as g
import torch

from graft_mmaudio.clip.model import Clip, ClipConfig, load_state_dict_safe
from graft_mmaudio.net.networks import MMAudio
from graft_mmaudio.net.sequence_config import CONFIG_16K, CONFIG_44K, SequenceConfig
from graft_mmaudio.synchformer.synchformer import Synchformer
from graft_mmaudio.vae.vae import get_my_vae

# Companion file names per mode, in order of preference (the names the upstream release and the safetensors conversions use).
COMPANIONS = {
    "vae": {"16k": ["v1-16.pth", "v1-16.safetensors"], "44k": ["v1-44.pth", "v1-44.safetensors"]},
    "vocoder": {
        "16k": ["best_netG.pt", "best_netG.safetensors"],
        "44k": ["bigvgan_v2_44khz_128band_512x/bigvgan_generator.pt", "bigvgan_generator.pt", "bigvgan_v2_44khz_128band_512x.pt",
                "bigvgan_v2_44khz_128band_512x.safetensors"],
    },
    "synchformer": {"any": ["synchformer_state_dict.pth", "synchformer_state_dict.safetensors", "synchformer.safetensors"]},
    "clip": {"any": ["open_clip_pytorch_model.bin", "open_clip_model.safetensors", "open_clip_pytorch_model.safetensors",
                     "dfn5b_clip_vit_h_14.safetensors"]},
}
CLIP_IGNORED = {"logit_scale", "logit_bias", "visual.attn_mask"}  # training-only entries some open_clip files carry
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


@dataclass(frozen=True)
class Variant:
    """The flow transformer's layout, read from its tensors (the released files carry no config)."""

    name: str
    mode: str  # "16k" or "44k"
    latent_dim: int
    hidden_dim: int
    depth: int
    fused_depth: int
    clip_dim: int
    sync_dim: int
    text_dim: int
    v2: bool

    @property
    def heads(self) -> int:
        return self.hidden_dim // 64

    @property
    def seq(self) -> SequenceConfig:
        return CONFIG_16K if self.mode == "16k" else CONFIG_44K


def read_state(path: Path) -> dict[str, torch.Tensor]:
    try:
        sd = load_state_dict_safe(path)
    except Exception as e:  # unpickling refusals and unreadable files both end up here
        raise g.UserError(f"{path.name} could not be read as a weights file ({type(e).__name__}: {e})") from None
    for prefix in ("model.", "module."):
        if sd and all(k.startswith(prefix) for k in sd):
            sd = {k[len(prefix):]: v for k, v in sd.items()}
    return sd


def detect(shapes: dict[str, tuple]) -> Variant:
    """The Variant a state dict (name -> shape) describes."""
    need = ("latent_mean", "audio_input_proj.0.weight", "t_embed.mlp.0.weight", "sync_pos_emb", "empty_clip_feat", "empty_string_feat")
    missing = [k for k in need if k not in shapes]
    if missing:
        raise g.UserError("this is not an MMAudio flow transformer (missing " + ", ".join(missing[:3]) + ")")
    latent = int(shapes["latent_mean"][-1])
    if latent not in (20, 40):
        raise g.Unsupported(f"MMAudio with {latent} latent channels is not supported (16 kHz has 20, 44.1 kHz has 40)")
    hidden = int(shapes["audio_input_proj.0.weight"][0])
    joint = len({k.split(".")[1] for k in shapes if k.startswith("joint_blocks.")})
    fused = len({k.split(".")[1] for k in shapes if k.startswith("fused_blocks.")})
    v2 = int(shapes["t_embed.mlp.0.weight"][1]) == hidden
    mode = "16k" if latent == 20 else "44k"
    size = "small" if hidden == 448 else ("medium" if joint + fused == 12 else "large")
    name = f"{size}_{mode}" + ("_v2" if v2 else "")
    return Variant(name, mode, latent, hidden, joint + fused, fused, int(shapes["empty_clip_feat"][-1]), int(shapes["sync_pos_emb"][-1]),
                   int(shapes["empty_string_feat"][-1]), v2)


def find_companions(net_path: Path, mode: str) -> dict[str, Path]:
    """The companion files next to the flow transformer; a UserError names every one that is missing."""
    folder = net_path.parent
    found: dict[str, Path] = {}
    missing: list[str] = []
    for kind, by_mode in COMPANIONS.items():
        names = by_mode.get(mode) or by_mode["any"]
        hit = next((folder / n for n in names if (folder / n).is_file()), None)
        if hit is None:
            hit = next((folder.parent / "ext_weights" / Path(n).name for n in names if (folder.parent / "ext_weights" / Path(n).name).is_file()), None)
        if hit is None:
            missing.append(f"{kind} ({' or '.join(Path(n).name for n in names[:2])})")
        else:
            found[kind] = hit
    if missing:
        raise g.UserError(f"the MMAudio files next to {net_path.name} are incomplete; missing: " + "; ".join(missing))
    return found


def _vocoder_state(path: Path) -> dict[str, torch.Tensor]:
    obj = read_state_raw(path)
    return obj["generator"] if isinstance(obj.get("generator"), dict) else obj


def read_state_raw(path: Path) -> dict:
    if path.suffix.lower() == ".safetensors":
        from safetensors.torch import load_file

        return load_file(str(path))
    try:
        return torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:
        raise g.UserError(f"{path.name} could not be read as a weights file ({type(e).__name__}: {e})") from None


class Bundle(torch.nn.Module):
    """Everything one generation needs, so the model manager moves and frees it as one unit."""

    def __init__(self, variant: Variant, net: MMAudio, clip: Clip, sync: Synchformer, vae: torch.nn.Module, vocoder: torch.nn.Module):
        super().__init__()
        self.variant = variant
        self.net, self.clip, self.sync, self.vae, self.vocoder = net, clip, sync, vae, vocoder


def clip_config(shapes: dict[str, tuple]) -> ClipConfig:
    """The CLIP layout from a file's tensor shapes (ViT-H/14 for the real DFN5B file; smaller towers are accepted)."""
    need = ("visual.conv1.weight", "visual.proj", "visual.positional_embedding", "token_embedding.weight", "text_projection")
    missing = [k for k in need if k not in shapes]
    if missing:
        raise g.UserError("this is not an open_clip CLIP checkpoint (missing " + ", ".join(missing[:3]) + ")")
    width, _, patch, _ = shapes["visual.conv1.weight"]
    grid = int(round((shapes["visual.positional_embedding"][0] - 1) ** 0.5))
    layers = len({k.split(".")[3] for k in shapes if k.startswith("visual.transformer.resblocks.")})
    tlayers = len({k.split(".")[2] for k in shapes if k.startswith("transformer.resblocks.")})
    text_width = int(shapes["token_embedding.weight"][1])
    return ClipConfig(embed_dim=int(shapes["visual.proj"][1]), image_size=grid * int(patch), patch_size=int(patch), vision_width=int(width),
                      vision_layers=layers, vision_heads=max(1, int(width) // 80) if int(width) % 80 == 0 else max(1, int(width) // 64),
                      vision_mlp=int(shapes["visual.transformer.resblocks.0.mlp.c_fc.weight"][0]),
                      context_length=int(shapes["positional_embedding"][0]), vocab_size=int(shapes["token_embedding.weight"][0]),
                      text_width=text_width, text_heads=max(1, text_width // 64), text_layers=tlayers)


def build_net(variant: Variant, state: dict[str, torch.Tensor]) -> MMAudio:
    seq = variant.seq
    net = MMAudio(latent_dim=variant.latent_dim, clip_dim=variant.clip_dim, sync_dim=variant.sync_dim, text_dim=variant.text_dim,
                  hidden_dim=variant.hidden_dim, depth=variant.depth, fused_depth=variant.fused_depth, num_heads=variant.heads,
                  latent_seq_len=seq.latent_seq_len, clip_seq_len=seq.clip_seq_len, sync_seq_len=seq.sync_seq_len, v2=variant.v2)
    net.load_weights(dict(state))
    return net.eval().requires_grad_(False)


def load_bundle(net_path: Path, dtype: torch.dtype) -> Bundle:
    from graft_mmaudio import vocoder

    state = read_state(net_path)
    variant = detect({k: tuple(v.shape) for k, v in state.items()})
    files = find_companions(net_path, variant.mode)
    net = build_net(variant, state)
    del state

    sd = read_state(files["clip"])
    sd = {k: v for k, v in sd.items() if k != "visual.attn_mask"}
    clip = Clip(clip_config({k: tuple(v.shape) for k, v in sd.items()}))
    res = clip.load_state_dict(sd, strict=False)
    unexpected = [k for k in res.unexpected_keys if k not in CLIP_IGNORED]
    if res.missing_keys or unexpected:
        raise g.UserError(f"{files['clip'].name} does not match DFN5B CLIP ViT-H/14: missing {res.missing_keys[:3]}, unexpected {unexpected[:3]}")
    del sd
    clip.eval().requires_grad_(False)

    sync = Synchformer()
    sync.load_state_dict(read_state(files["synchformer"]))
    sync.eval().requires_grad_(False)

    vae = get_my_vae(variant.mode).eval()
    vae.load_state_dict(read_state(files["vae"]))
    vae.remove_weight_norm()
    del vae.encoder  # generation only decodes
    vae.requires_grad_(False)

    voc = vocoder.load(variant.mode, _vocoder_state(files["vocoder"]))
    bundle = Bundle(variant, net, clip, sync, vae, voc)
    bundle.to(dtype)
    bundle.vae.float()  # the small decoders stay in float32: the spectrogram range is wide
    bundle.vocoder.float()
    return bundle
