"""Harness of Pixal3D for `python -m graft_core_dev.check_family pixal3d` (dev-only; the toy family is the reference).

Tiny random checkpoints in the release's layouts: one file per stage (the sparse-structure flow on a 4^3 grid, its sibling
.json says so; a 512 shape flow; the 1024 texture flow) and the repackaged all-stages file, a DINOv3 + NAF encoder file
(transformers 4.56 names, NAF under `naf.`) and TRELLIS's sparse-structure decoder upsampling 4x. Chains: image prompt ->
sparse structure -> shape latent -> texture latent -> voxel mesh -> render (twice, seeds 11 and 12), a two-view
multi-view prompt through stages read from the all-stages file, and the release's 1024 cascade through TRELLIS.2's upsampling
and decoders (its tiny SC-VAE decoders). `dry` dry-loads the captured headers
(`$GRAFT_SCRATCH_DIR/headers/pixal3d/`: every release stage, the repackaged files and the encoder).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

NAME = "pixal3d"
PLUGIN = "python/plugins/graft-3d"
EXAMPLES = ["python/plugins/graft-3d/examples/pixal3d-image-1024.graft",
            "python/plugins/graft-3d/examples/pixal3d-multiview-1024.graft"]
MODEL_FOLDER = "mesh_models"
DRY = ("ss_flow", "shape_512", "tex_1024", "all_stages", "encoder")
SIZE = 64
SHAPES = {name: {"render.image": (2, SIZE, SIZE, 3), "render.mask": (2, SIZE, SIZE)} for name in ("full", "full_seed2")}
DIFFERENT = [("full", "shape.latent", "full_seed2", "shape.latent"), ("full", "texture.latent", "full_seed2", "texture.latent")]
EQUAL = [("full", "ss.voxels", "full_seed2", "ss.voxels")]

C, HEADS, BLOCKS, HIDDEN = 64, 4, 2, 64  # flow width and heads, DINOv3 width (one head of 64)
IMAGE, UPSAMPLE = 160, 320  # 10 x 10 patches (the 9 x 9 NAF window fits), NAF at 2x


def _randomise(state: dict, gen) -> dict:
    import torch

    out = {}
    for k, v in state.items():
        if not v.is_floating_point():
            out[k] = v
        elif k.endswith(("gamma", "norm2.weight", "norm1.weight")) or ".norm" in k and k.endswith("weight"):
            out[k] = 1 + torch.randn(v.shape, generator=gen) * 0.05
        else:
            out[k] = torch.randn(v.shape, generator=gen) * (0.2 if k.startswith(("input_layer", "out_layer")) else 0.05)
    return out


def _flow(gen, stage: str, cin: int, cout: int, proj_in: int) -> dict:
    from graft_3d.pixal3d.flow import build
    from graft_3d.trellis2.flow import FlowConfig

    cfg = FlowConfig(stage=stage, in_channels=cin, out_channels=cout, model_channels=C, cond_channels=HIDDEN, num_blocks=BLOCKS, num_heads=HEADS,
                     mlp_hidden=2 * C, resolution=4 if stage == "ss_flow" else 32)
    return _randomise(build(cfg, proj_in).state_dict(), gen)


def _decoder(gen) -> dict:
    from graft_3d.trellis2.ss_vae import DecoderConfig, SparseStructureDecoder

    return _randomise(SparseStructureDecoder(DecoderConfig(latent_channels=8, out_channels=1, channels=(32, 16, 8), num_res_blocks=2,
                                                           num_res_blocks_middle=2)).state_dict(), gen)


def _encoder(seed: int) -> dict:
    import torch
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    from graft_3d.pixal3d.naf import NAF

    torch.manual_seed(seed)
    model = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=HIDDEN, intermediate_size=128, num_hidden_layers=2, num_attention_heads=1, patch_size=16,
                                           num_register_tokens=4, rope_theta=100.0, pos_embed_rescale=2.0, key_bias=False))
    state = {k.replace("model.layer.", "layer."): v.contiguous() for k, v in model.state_dict().items() if "inv_freq" not in k}
    naf = NAF()
    naf.image_encoder.rope.periods.copy_(100.0 ** (2 * torch.arange(16, dtype=torch.float32) / 32))
    gen = torch.Generator().manual_seed(seed + 1)
    for k, v in naf.state_dict().items():
        state[f"naf.{k}"] = v if k.endswith("periods") else (1 + 0.05 * torch.randn(v.shape, generator=gen) if "norm" in k and k.endswith("weight")
                                                             else 0.1 * torch.randn(v.shape, generator=gen))
    return state


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers

    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    ss, shape, tex = _flow(gen, "ss_flow", 8, 8, HIDDEN), _flow(gen, "shape_flow", 32, 32, 2 * HIDDEN), _flow(gen, "tex_flow", 64, 32, 2 * HIDDEN)
    bf16 = torch.bfloat16
    files = {
        "ss_flow": writers.write_safetensors(root / "ss_flow_img_dit_tiny_64_bf16.safetensors", ss, dtype=torch.float32),
        "shape_512": writers.write_safetensors(root / "slat_flow_img2shape_dit_tiny_512_bf16.safetensors", shape, dtype=torch.float32),
        "tex_1024": writers.write_safetensors(root / "slat_flow_imgshape2tex_dit_tiny_1024_bf16.safetensors", tex, dtype=torch.float32),
        "ss_decoder": writers.write_safetensors(root / "ss_dec_conv3d_tiny_fp16.safetensors", _decoder(gen), dtype=torch.float16),
        "encoder": writers.write_safetensors(root / "dino_v3_L_naf_tiny_fp32.safetensors", _encoder(seed), dtype=torch.float32),
    }
    from graft_3d_dev.families import trellis2 as t2h  # TRELLIS.2's tiny SC-VAE decoders (the cascade and the decoders are its nodes)

    files["shape_decoder"] = writers.write_safetensors(root / "shape_dec_next_dc_tiny_fp16.safetensors", t2h._sc_vae(gen, 7, True), dtype=torch.float16)
    files["tex_decoder"] = writers.write_safetensors(root / "tex_dec_next_dc_tiny_fp16.safetensors", t2h._sc_vae(gen, 6, False), dtype=torch.float16)
    combined = {}
    for prefix, part in (("structure_model", ss), ("img2shape_512", shape), ("img2shape", shape), ("shape2txt", tex)):
        combined |= {f"model.{prefix}.{k}": v for k, v in part.items()}
    # The names match the examples' file patterns, so `graft validate` resolves them.
    files["all_stages"] = writers.write_safetensors(root / "pixal3d_multiview_bf16_tiny.safetensors", combined, dtype=bf16, metadata={"format": "pt"})
    files["all_stages_single"] = writers.write_safetensors(root / "pixal3d_bf16_tiny.safetensors", combined, dtype=bf16, metadata={"format": "pt"})
    files["ss_flow"].with_suffix(".json").write_text(json.dumps({"name": "SparseStructureFlowModel", "args": {"resolution": 4}}), encoding="utf-8")
    return files


def _images(views: int = 1, as_list: bool = False):
    import graft as g
    import torch
    from graft_worker import _protocol as p

    rgbs, masks = [], []
    for v in range(views):
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, 96), torch.linspace(-1, 1, 96), indexing="ij")
        disc = (((xx + 0.15 * v) * 1.3) ** 2 + yy**2 < 0.45).float()
        rgbs.append(torch.stack([0.8 * disc + 0.1, 0.3 + 0.4 * (xx + 1) / 2, 0.6 - 0.3 * disc], dim=-1))
        masks.append(disc)
    if as_list:  # one instance of a variadic port per view
        return (p.ValueDesc(ty="List<Image>", repr=p.ValueReprList(items=[p.ValueDesc(ty="Image", repr=p.ValueReprInline(value=g.ImageValue(r[None].clamp(0, 1))))
                                                                          for r in rgbs])),
                p.ValueDesc(ty="List<Mask>", repr=p.ValueReprList(items=[p.ValueDesc(ty="Mask", repr=p.ValueReprInline(value=g.MaskValue(m[None])))
                                                                         for m in masks])))
    return (p.ValueDesc(ty="Image", repr=p.ValueReprInline(value=g.ImageValue(torch.stack(rgbs).clamp(0, 1)))),
            p.ValueDesc(ty="Mask", repr=p.ValueReprInline(value=g.MaskValue(torch.stack(masks)))))


def _file(path: Path, kind: str, arch: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(step: str, role: str, stage: str = "auto") -> dict:
        return {"id": step, "node": "LoadPixal3DModel", "inputs": {"file": _file(files[role], "mesh_model", "pixal3d"), "stage": stage, "dtype": "auto"}}

    enc = {"id": "enc", "node": "LoadPixal3DEncoder", "inputs": {"file": _file(files["encoder"], "image_encoder", "dinov3")}}
    dec = {"id": "ss_dec", "node": "LoadTrellis2Model", "inputs": {"file": _file(files["ss_decoder"], "mesh_model", "trellis2"), "dtype": "auto"}}
    loads = [load("ss_flow", "ss_flow"), load("shape_flow", "shape_512"), load("tex_flow", "tex_1024"), enc, dec]
    small = {"image_size": IMAGE}
    up = {"image_size": IMAGE, "upsample": UPSAMPLE}

    def stages(prompt: str, seed: int, ss: str = "ss_flow", shape: str = "shape_flow", tex: str = "tex_flow", grid: int = 8) -> list[dict]:
        return [{"id": "ss", "node": "Pixal3DSparseStructure", "inputs": {"flow": {"$from": f"{ss}.model"}, "decoder": {"$from": "ss_dec.model"},
                                                                          "encoder": {"$from": "enc.encoder"}, "prompt": {"$from": prompt}, "seed": 7,
                                                                          "steps": 3, "resolution": grid, **small}},
                {"id": "shape", "node": "Pixal3DShapeLatent", "inputs": {"flow": {"$from": f"{shape}.model"}, "encoder": {"$from": "enc.encoder"},
                                                                         "prompt": {"$from": prompt}, "voxels": {"$from": "ss.voxels"}, "seed": seed,
                                                                         "steps": 3, **up}},
                {"id": "texture", "node": "Pixal3DTextureLatent", "inputs": {"flow": {"$from": f"{tex}.model"}, "encoder": {"$from": "enc.encoder"},
                                                                             "prompt": {"$from": prompt}, "shape": {"$from": "shape.latent"},
                                                                             "seed": seed, "steps": 3, **up}}]

    def full(seed: int) -> list[dict]:
        image, mask = _images()
        return [*loads, {"id": "prompt", "node": "Pixal3DImagePrompt", "inputs": {"image": image, "mask": mask, "fov": 40.0}},
                *stages("prompt.prompt", seed),
                {"id": "mesh", "node": "VoxelsToMesh", "inputs": {"voxels": {"$from": "ss.voxels"}}},
                {"id": "render", "node": "RenderMesh", "inputs": {"mesh": {"$from": "mesh.mesh"}, "frames": 2, "width": SIZE, "height": SIZE}}]

    def multiview() -> list[dict]:
        images, masks = _images(2, as_list=True)
        return [load("ss_flow", "ss_flow"), load("all_shape", "all_stages", "shape_512"), load("all_tex", "all_stages", "tex_1024"), enc, dec,
                {"id": "prompt", "node": "Pixal3DMultiViewPrompt", "inputs": {"images": images, "masks": masks, "azimuths": "0, 90", "fov": 20.0}},
                *stages("prompt.prompt", 5, shape="all_shape", tex="all_tex")]

    def t2(step: str, role: str) -> dict:
        return {"id": step, "node": "LoadTrellis2Model", "inputs": {"file": _file(files[role], "mesh_model", "trellis2"), "dtype": "auto"}}

    # The release's cascade: 512 shape -> grown cells (TRELLIS.2 upsample) -> 1024 shape and texture -> TRELLIS.2 decoders.
    # grid 4, as in TRELLIS.2's: the grown cells stay near a thousand tokens, so the attention cross-check fits in memory.
    image, mask = _images()
    cascade = [*loads, load("hr_shape", "all_stages_single", "shape_1024"), t2("shape_dec", "shape_decoder"), t2("tex_dec", "tex_decoder"),
               {"id": "prompt", "node": "Pixal3DImagePrompt", "inputs": {"image": image, "mask": mask}},
               *stages("prompt.prompt", 11, grid=4)[:2],
               {"id": "grow", "node": "Trellis2UpsampleStructure", "inputs": {"decoder": {"$from": "shape_dec.model"}, "latent": {"$from": "shape.latent"},
                                                                               "resolution": 1024}},
               {"id": "shape_hr", "node": "Pixal3DShapeLatent", "inputs": {"flow": {"$from": "hr_shape.model"}, "encoder": {"$from": "enc.encoder"},
                                                                            "prompt": {"$from": "prompt.prompt"}, "voxels": {"$from": "grow.voxels"}, "seed": 11,
                                                                            "steps": 2, **up}},
               {"id": "texture", "node": "Pixal3DTextureLatent", "inputs": {"flow": {"$from": "tex_flow.model"}, "encoder": {"$from": "enc.encoder"},
                                                                            "prompt": {"$from": "prompt.prompt"}, "shape": {"$from": "shape_hr.latent"},
                                                                            "seed": 11, "steps": 2, **up}},
               {"id": "dec_shape", "node": "Trellis2DecodeShape", "inputs": {"decoder": {"$from": "shape_dec.model"}, "latent": {"$from": "shape_hr.latent"}}},
               {"id": "dec_tex", "node": "Trellis2DecodeTexture", "inputs": {"decoder": {"$from": "tex_dec.model"}, "latent": {"$from": "texture.latent"},
                                                                             "shape": {"$from": "dec_shape.ovoxel"}}}]

    return {"loaders": [*loads, load("all_ss", "all_stages", "ss_flow")], "full": full(11), "full_seed2": full(12), "multiview": multiview(),
            "cascade": cascade}


def dry(header: dict):
    """The network a header holds (a Pixal3D stage, every stage of the repackaged file, or the encoder) on meta."""
    import torch.nn as nn

    from graft_core_dev.tiny.dry import DryReport, dry_load

    from graft_3d.pixal3d import encoder, loaders
    from graft_3d.pixal3d.flow import build
    from graft_3d.trellis2 import loaders as t2

    shapes = {k: getattr(v, "shape", v) for k, v in header.items()}
    if "embeddings.register_tokens" in shapes:
        cfg = encoder.dino_config(shapes)
        naf = any(k.startswith("naf.") for k in shapes)

        def build_enc(_s):
            return encoder.Pixal3DEncoder(cfg, naf)

        def convert(s):
            return {(k if k.startswith("naf.") else "dino." + ("model." + k if k.startswith("layer.") else k)): v for k, v in s.items()}

        import torch

        with torch.device("meta"):
            probe = build_enc(None)
        if not any(k.startswith("dino.model.") for k in probe.state_dict()):  # older transformers keep layer.N at the root
            def convert(s):  # noqa: F811
                return {(k if k.startswith("naf.") else "dino." + k): v for k, v in s.items()}
        return dry_load(header, build_enc, convert)
    if not loaders.is_pixal3d(shapes):
        return DryReport(error="not a Pixal3D checkpoint")

    def stage_net(part: dict) -> nn.Module:
        renamed = loaders._renamed(part)
        flow = t2.flow_config(renamed, t2.stage_of(renamed))
        return build(flow, int(part[loaders._PROJ][1]))

    combined = loaders.combined_stages(shapes)
    if combined:
        def build_all(_s):
            nets = nn.Module()
            for prefix in combined.values():
                part = {k[len(prefix):]: v for k, v in shapes.items() if k.startswith(prefix)}
                nets.add_module(prefix[len("model."):-1], stage_net(part))
            return nets

        return dry_load(header, build_all, lambda s: {k[len("model."):]: v for k, v in s.items()})
    return dry_load(header, lambda _s: stage_net(shapes), lambda s: {k: v for k, v in s.items() if k not in loaders._IGNORED})
