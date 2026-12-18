"""The face restoration networks as model-manager modules: GFPGAN v1.4 and RestoreFormer through spandrel, RestoreFormer++
from spandrel's RestoreFormer blocks (read from the file's state dict, weights-only). All work on a 512 x 512 aligned face in
-1..1 and return the restored face the same way."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft_core.image.upscale import file_sha256, read_state_dict

SUPPORTED = ("GFPGAN", "RestoreFormer")


class RestoreFormerPlusPlus(torch.nn.Module):
    """wzhouxiff/RestoreFormerPlusPlus `VQVAEGANMultiHeadTransformer(head_size=4, ex_multi_scale_num=1)` (Apache-2.0): the
    RestoreFormer network with 4 heads instead of 8 and cross attention to the encoder at 32 x 32 as well as at 16 x 16."""

    def __init__(self):
        super().__init__()
        from spandrel.architectures.RestoreFormer import RestoreFormer

        base = RestoreFormer(head_size=4)
        self.encoder, self.quantize = base.encoder, base.quantize
        self.quant_conv, self.post_quant_conv = base.quant_conv, base.post_quant_conv
        self.decoder = type(base.decoder)(ch=64, out_ch=3, ch_mult=(1, 2, 2, 4, 4, 8), num_res_blocks=2, attn_resolutions=(16, 32),
                                          resolution=512, z_channels=256, head_size=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(x)
        for level, up in enumerate(self.decoder.up):  # the 32 x 32 level reads the encoder's output of that level
            if len(up.attn) and f"block_{level}_atten" not in feats:
                feats[f"block_{level}_atten"] = feats[f"block_{level}"]
        quant = self.quantize(self.quant_conv(feats["out"]))[0]
        return self.decoder(self.post_quant_conv(quant), feats)


class FaceNet(torch.nn.Module):
    def __init__(self, net: torch.nn.Module, arch: str, name: str):
        super().__init__()
        self.net, self.arch, self.name = net, arch, name

    @torch.inference_mode()
    def run(self, face: torch.Tensor) -> torch.Tensor:
        """`[1, 3, 512, 512]` in 0..1 (float32, on the module's device) -> the restored face in 0..1."""
        # GFPGAN draws fresh StyleGAN noise on every call unless told to use the noise its file holds: the same face, the same result
        fixed = {"return_rgb": False, "randomize_noise": False} if self.arch == "GFPGAN" else {}
        out = self.net(face * 2.0 - 1.0, **fixed)
        if isinstance(out, (tuple, list)):
            out = out[0]
        return ((out.float() + 1.0) / 2.0).clamp_(0.0, 1.0)


def build(path: Path, name: str) -> FaceNet:
    from spandrel import ModelLoader

    state = {k.removeprefix("vqvae."): v for k, v in read_state_dict(path).items()}  # the RestoreFormer releases' prefix
    try:
        if "quantize.embedding.weight" in state and "decoder.up.4.attn.0.q.weight" in state:
            net = RestoreFormerPlusPlus()
            net.load_state_dict(state)
            return FaceNet(net.eval(), "RestoreFormer++", name)
        descriptor = ModelLoader().load_from_state_dict(state)
    except Exception as exc:  # noqa: BLE001 - spandrel raises its own error types
        raise g.ModelLoadError(f"{name} is not a face restoration network Graft can read; pick GFPGAN v1.4 or RestoreFormer++ "
                               f"({type(exc).__name__}{': ' + str(exc)[:160] if str(exc) else ''})") from exc
    arch = descriptor.architecture.id
    if arch not in SUPPORTED:
        raise g.Unsupported(f"{name} is a {arch} network; face restoration supports GFPGAN v1.4 and RestoreFormer++ (CodeFormer comes as a separate plugin)")
    if descriptor.input_channels != 3 or descriptor.output_channels != 3:
        raise g.Unsupported(f"{name} takes {descriptor.input_channels} and returns {descriptor.output_channels} channels; only 3 -> 3 is supported")
    return FaceNet(descriptor.eval().model, arch, name)


def entry(ctx: g.Context, ref: g.ModelFileRef, residency: str):
    """The model-manager entry of a face restoration file (built on first use, kept by the manager)."""
    path = Path(ctx.resolve_model(ref))
    name = ref.name or path.name
    sha = ref.sha256 or file_sha256(path)
    return ctx.models.get(f"graft.face_restore:{sha}", load=lambda: build(path, name), label=name, arch="face_restore", residency=residency)
