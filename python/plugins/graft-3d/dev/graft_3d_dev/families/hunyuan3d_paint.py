"""Harness file of Hunyuan3D 2.1 paint for `python -m graft_core_dev.check_family hunyuan3d_paint`.

A tiny random paint folder in the release's layout (`model_index.json`, `unet/config.json` + one pickled state dict with the
multi-view UNet under `unet.` and the reference UNet under `unet_dual.`, `vae/` with diffusers < 0.14 attention names,
`scheduler/`), a tiny DINOv2 folder (SwiGLU, transformers 4.x names) and the tiny Hunyuan3D shape file of the shape harness.
The chains run image -> shape -> mesh -> paint views -> paint -> bake (no render of the baked mesh: the xatlas atlas
follows tiny changes of the marching-cubes vertices, so a render is not comparable across attention kernels); `dry` dry-loads the captured headers of the
release's UNet and VAE and of facebook/dinov2-giant (`$GRAFT_SCRATCH_DIR/headers/hunyuan3d_paint/`).
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "hunyuan3d_paint"
PLUGIN = "python/plugins/graft-3d"
# The example also loads a Real-ESRGAN upscaler (kind upscale, from an upscale_models folder), which the harness's single
# model folder cannot provide: validate it against a root with an upscale_models folder instead.
EXAMPLES: list[str] = []
MODEL_FOLDER = "mesh_models"
SIZE = 64
VIEWS = 6
SHAPES = {name: {"paint.albedo": (VIEWS, SIZE, SIZE, 3), "paint.metallic_roughness": (VIEWS, SIZE, SIZE, 3)}
          for name in ("full", "full_seed2", "drop")}
EQUAL = [("full", "views.views", "full_seed2", "views.views"), ("full", "mesh.mesh", "full_seed2", "mesh.mesh")]
DIFFERENT = [("full", "paint.albedo", "full_seed2", "paint.albedo"), ("full", "paint.albedo", "drop", "paint.albedo")]
SPARSE = {"paint": {"kind": "mesh_model", "arch": "hunyuan3d_paint"}, "dino": {"kind": "image_encoder", "arch": "dinov2"}}

UNET = {"block_out_channels": [32, 64], "attention_head_dim": [2, 4], "layers_per_block": 1, "cross_attention_dim": 1024,
        "down_block_types": ["CrossAttnDownBlock2D", "DownBlock2D"], "up_block_types": ["UpBlock2D", "CrossAttnUpBlock2D"],
        "use_linear_projection": True, "norm_num_groups": 32, "sample_size": 8, "out_channels": 4, "_class_name": "UNet2DConditionModel"}
VAE = {"_class_name": "AutoencoderKL", "in_channels": 3, "out_channels": 3, "latent_channels": 4, "layers_per_block": 1, "norm_num_groups": 32,
       "block_out_channels": [32, 32, 32, 32], "down_block_types": ["DownEncoderBlock2D"] * 4, "up_block_types": ["UpDecoderBlock2D"] * 4,
       "sample_size": SIZE}
DINO = {"model_type": "dinov2", "hidden_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2, "mlp_ratio": 4, "patch_size": 14,
        "image_size": 28, "layer_norm_eps": 1e-6, "layerscale_value": 1.0, "use_swiglu_ffn": True, "qkv_bias": True, "hidden_act": "gelu",
        "num_channels": 3, "architectures": ["Dinov2Model"]}
_OLD_VAE = ((".to_q.", ".query."), (".to_k.", ".key."), (".to_v.", ".value."), (".to_out.0.", ".proj_attn."))
_OLD_DINO = (("attention.q_proj.", "attention.attention.query."), ("attention.k_proj.", "attention.attention.key."),
             ("attention.v_proj.", "attention.attention.value."), ("attention.o_proj.", "attention.output.dense."))


def _paint_folder(folder: Path, seed: int) -> Path:
    import torch

    from graft_3d.hunyuan3d.paint.config import SCHEDULER, unet_config
    from graft_3d.hunyuan3d.paint.loaders import paint_network, vae_network

    for sub in ("unet", "vae", "scheduler"):
        (folder / sub).mkdir(parents=True, exist_ok=True)
    (folder / "model_index.json").write_text(json.dumps({"_class_name": "HunyuanPaintPipeline", "unet": ["modules", "UNet2p5DConditionModel"],
                                                         "vae": ["diffusers", "AutoencoderKL"]}), encoding="utf-8")
    (folder / "unet" / "config.json").write_text(json.dumps(UNET), encoding="utf-8")
    (folder / "vae" / "config.json").write_text(json.dumps(VAE), encoding="utf-8")
    (folder / "scheduler" / "scheduler_config.json").write_text(json.dumps({"_class_name": "DDIMScheduler", **SCHEDULER}), encoding="utf-8")
    torch.manual_seed(seed)
    shapes = {"unet.conv_in.weight": (32, 12, 3, 3), "unet_dual.conv_in.weight": (32, 4, 3, 3)}
    cfg = {"main": unet_config(UNET, shapes, "unet."), "dual": unet_config(UNET, shapes, "unet_dual."), "dino_dim": DINO["hidden_size"], "text_tokens": 8}
    net = paint_network(cfg)
    with torch.no_grad():
        for name, p in net.named_parameters():
            if "learned_text_clip" in name:
                p.normal_(0, 1)
            elif p.ndim == 1 and p.shape[0] > 1:
                p.add_(torch.randn_like(p) * 0.05)
            elif "to_out" in name or "conv_out" in name:
                p.normal_(0, 0.05)  # diffusers leaves some of these small: give every added attention a visible effect
    torch.save({k: v.detach().to(torch.float16).contiguous() for k, v in net.state_dict().items()}, folder / "unet" / "diffusion_pytorch_model.bin")
    vae = vae_network(VAE)
    state = {}
    for k, v in vae.state_dict().items():
        if ".attentions." in k:
            for new, old in _OLD_VAE:
                k = k.replace(new, old)
        state[k] = v.detach().to(torch.float16).contiguous()
    torch.save(state, folder / "vae" / "diffusion_pytorch_model.bin")
    return folder


def _dino_folder(folder: Path, seed: int) -> Path:
    import torch
    from safetensors.torch import save_file

    from graft_3d.hunyuan3d.paint.loaders import dino_network

    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed + 1)
    model = dino_network({k: v for k, v in DINO.items() if k not in ("model_type", "architectures")})
    state = {}
    sd = model.state_dict()
    for k, v in sd.items():
        if ".mlp.up_proj." in k:
            continue
        if ".mlp.gate_proj." in k:  # the release's fused SwiGLU input: gate rows, then up rows
            v = torch.cat([v, sd[k.replace(".gate_proj.", ".up_proj.")]], dim=0)
            k = k.replace(".gate_proj.", ".weights_in.")
        k = k.replace(".mlp.down_proj.", ".mlp.weights_out.")
        for new, old in _OLD_DINO:
            k = k.replace(new, old)
        state[k] = v.detach().contiguous()
    save_file(state, str(folder / "model.safetensors"), metadata={"format": "pt"})
    (folder / "config.json").write_text(json.dumps(DINO, indent=2), encoding="utf-8")
    return folder


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    from graft_3d_dev.families import hunyuan3d

    root.mkdir(parents=True, exist_ok=True)
    shape = hunyuan3d.write(root, seed, repo)["model"]
    return {"paint": _paint_folder(root / "hunyuan3d-paintpbr-v2-1-tiny", seed), "dino": _dino_folder(root / "dinov2-giant-tiny", seed), "shape": shape}


def _file(path: Path, kind: str, arch: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    from graft_3d_dev.families.hunyuan3d import _image

    def loads() -> list[dict]:
        return [{"id": "shape", "node": "LoadHunyuan3D", "inputs": {"file": _file(files["shape"], "mesh_model", "hunyuan3d"), "dtype": "auto"}},
                {"id": "load", "node": "LoadHunyuan3DPaint", "inputs": {"folder": _file(files["paint"], "mesh_model", "hunyuan3d_paint"),
                                                                        "dino": _file(files["dino"], "image_encoder", "dinov2"), "dtype": "auto"}}]

    def full(seed: int, guidance: float = 3.0) -> list[dict]:
        image, mask = _image()
        return [*loads(),
                {"id": "cond", "node": "Hunyuan3DEncodeImage", "inputs": {"encoder": {"$from": "shape.encoder"}, "image": image, "mask": mask}},
                {"id": "latent", "node": "Hunyuan3DShapeLatent", "inputs": {"model": {"$from": "shape.model"}, "conditioning": {"$from": "cond.conditioning"},
                                                                         "seed": 11, "steps": 3, "guidance": 5.0}},
                {"id": "mesh", "node": "Hunyuan3DDecodeShape", "inputs": {"vae": {"$from": "shape.vae"}, "latent": {"$from": "latent.latent"},
                                                                          "resolution": 16, "chunk": 2048}},
                {"id": "views", "node": "Hunyuan3DPaintViews", "inputs": {"mesh": {"$from": "mesh.mesh"}, "resolution": SIZE}},
                {"id": "paint", "node": "Hunyuan3DPaint", "inputs": {"paint": {"$from": "load.paint"}, "vae": {"$from": "load.vae"},
                                                                     "encoder": {"$from": "load.encoder"}, "views": {"$from": "views.views"},
                                                                     "image": image, "mask": mask, "seed": seed, "steps": 2, "guidance": guidance}},
                {"id": "bake", "node": "Hunyuan3DBakeTexture", "inputs": {"mesh": {"$from": "mesh.mesh"}, "views": {"$from": "views.views"},
                                                                          "albedo": {"$from": "paint.albedo"},
                                                                          "metallic_roughness": {"$from": "paint.metallic_roughness"},
                                                                          "texture_size": 256}}]

    return {"loaders": loads(), "full": full(21), "full_seed2": full(22), "drop": full(21, guidance=1.0)}


def dry(header: dict):
    """The release's paint UNet, its VAE or the DINOv2 ViT-g/14 (on meta), sized from the header."""
    from graft_core_dev.tiny.dry import DryReport, dry_load

    from graft_3d.hunyuan3d.paint import loaders
    from graft_3d.hunyuan3d.paint.config import UNET_DEFAULTS

    shapes = {k: tuple(getattr(v, "shape", v)) for k, v in header.items()}
    if loaders.is_paint_unet(shapes):
        cfg = {"main": loaders.unet_config(UNET_DEFAULTS, shapes, "unet."), "dual": loaders.unet_config(UNET_DEFAULTS, shapes, "unet_dual."),
               "dino_dim": shapes["unet.image_proj_model_dino.proj.weight"][1], "text_tokens": shapes["unet.learned_text_clip_albedo"][0]}
        return dry_load(header, lambda _s: loaders.paint_network(cfg))
    if "encoder.conv_in.weight" in shapes and "decoder.conv_out.weight" in shapes:
        cfg = {"in_channels": 3, "out_channels": 3, "latent_channels": shapes["decoder.conv_in.weight"][1], "layers_per_block": 2,
               "block_out_channels": [128, 256, 512, 512], "down_block_types": ["DownEncoderBlock2D"] * 4, "up_block_types": ["UpDecoderBlock2D"] * 4,
               "norm_num_groups": 32}
        return dry_load(header, lambda _s: loaders.vae_network(cfg), loaders.vae_rename)
    if "embeddings.patch_embeddings.projection.weight" in shapes and "encoder.layer.0.attention.attention.query.weight" in shapes:
        import torch

        width = shapes["embeddings.patch_embeddings.projection.weight"][0]
        depth = 1 + max(int(k.split(".")[2]) for k in shapes if k.startswith("encoder.layer."))
        cfg = {"hidden_size": width, "num_hidden_layers": depth, "num_attention_heads": width // 64, "patch_size": shapes["embeddings.patch_embeddings.projection.weight"][-1],
               "image_size": 518, "use_swiglu_ffn": any("weights_in" in k for k in shapes), "layerscale_value": 1.0, "qkv_bias": True}
        with torch.device("meta"):
            want = set(loaders.dino_network(cfg).state_dict())
        return dry_load(header, lambda _s: loaders.dino_network(cfg), lambda s: loaders.dino_convert(s, want))
    return DryReport(error="not a Hunyuan3D 2.1 paint UNet, its VAE or a DINOv2 encoder")
