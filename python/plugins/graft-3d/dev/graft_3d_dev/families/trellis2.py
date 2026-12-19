"""Harness file of TRELLIS.2 for `python -m graft_core_dev.check_family trellis2` (the toy family is the reference).

Tiny random checkpoints in the release's layouts (bf16 flows, fp16 decoders, a DINOv3 folder saved the way transformers
4.56 names its keys), the sparse-structure flow on a 4^3 grid (its sibling .json says so) and a decoder that upsamples it
4x, and SC-VAE shape and texture decoders with the release's five levels (16x) at small widths. The first chain loads
every stage in a worker process; the `full` chains run image -> conditioning -> sparse structure -> shape latent ->
texture latent -> shape and texture decoding (O-Voxel, dual-grid mesh) -> textured mesh export (clean-up,
simplification, UV atlas, PBR bake) and the generic mesh clean-up -> renders in-process, with the image passed as a value; `cascade` grows the shape latent's cells with the shape decoder (1024 cascade) and samples the shape again.
`dry` dry-loads captured headers of every stage and of DINOv3 (`$GRAFT_SCRATCH_DIR/headers/trellis2/`).
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "trellis2"
PLUGIN = "python/plugins/graft-3d"
EXAMPLES = ["python/plugins/graft-3d/examples/trellis2-structure-512.graft", "python/plugins/graft-3d/examples/trellis2-decode-512.graft",
            "python/plugins/graft-3d/examples/trellis2-image-to-glb-512.graft"]
MODEL_FOLDER = "mesh_models"
DRY = ("ss_flow", "ss_decoder", "shape_flow", "tex_flow", "shape_decoder", "tex_decoder")
SIZE = 64
SHAPES = {name: {"render.image": (2, SIZE, SIZE, 3), "render.mask": (2, SIZE, SIZE)} for name in ("full", "full_seed2")}
DIFFERENT = [("full", "shape.latent", "full_seed2", "shape.latent"), ("full", "texture.latent", "full_seed2", "texture.latent"),
             ("full", "dec_shape.ovoxel", "full_seed2", "dec_shape.ovoxel"), ("full", "dec_tex.mesh", "full_seed2", "dec_tex.mesh"),
             ("full", "glb.mesh", "full_seed2", "glb.mesh"), ("full", "cleaned.mesh", "full_seed2", "cleaned.mesh")]
EQUAL = [("full", "ss.voxels", "full_seed2", "ss.voxels")]  # the sparse structure keeps its seed; only the latents' seeds change

C, HEADS, COND, BLOCKS = 64, 4, 32, 2


def _flow(gen, cin: int, cout: int) -> dict:
    import torch

    def w(*s):
        return torch.randn(*s, generator=gen) * 0.05

    sd = {"t_embedder.mlp.0.weight": w(C, 256), "t_embedder.mlp.0.bias": w(C), "t_embedder.mlp.2.weight": w(C, C), "t_embedder.mlp.2.bias": w(C),
          "adaLN_modulation.1.weight": w(6 * C, C), "adaLN_modulation.1.bias": w(6 * C), "input_layer.weight": w(C, cin) * 4,
          "input_layer.bias": w(C), "out_layer.weight": w(cout, C) * 4, "out_layer.bias": w(cout)}
    hd = C // HEADS
    for i in range(BLOCKS):
        p = f"blocks.{i}."
        sd |= {p + "modulation": w(6 * C), p + "norm2.weight": 1 + w(C), p + "norm2.bias": w(C),
               p + "self_attn.to_qkv.weight": w(3 * C, C), p + "self_attn.to_qkv.bias": w(3 * C), p + "self_attn.to_out.weight": w(C, C),
               p + "self_attn.to_out.bias": w(C), p + "self_attn.q_rms_norm.gamma": 1 + w(HEADS, hd), p + "self_attn.k_rms_norm.gamma": 1 + w(HEADS, hd),
               p + "cross_attn.to_q.weight": w(C, C), p + "cross_attn.to_q.bias": w(C), p + "cross_attn.to_kv.weight": w(2 * C, COND),
               p + "cross_attn.to_kv.bias": w(2 * C), p + "cross_attn.to_out.weight": w(C, C), p + "cross_attn.to_out.bias": w(C),
               p + "cross_attn.q_rms_norm.gamma": 1 + w(HEADS, hd), p + "cross_attn.k_rms_norm.gamma": 1 + w(HEADS, hd),
               p + "mlp.mlp.0.weight": w(2 * C, C), p + "mlp.mlp.0.bias": w(2 * C), p + "mlp.mlp.2.weight": w(C, 2 * C), p + "mlp.mlp.2.bias": w(C)}
    return sd


def _decoder(gen, channels=(32, 16, 8)) -> dict:
    import torch

    def w(*s, scale=0.05):
        return torch.randn(*s, generator=gen) * scale

    sd = {"input_layer.weight": w(channels[0], 8, 3, 3, 3, scale=0.2), "input_layer.bias": w(channels[0])}

    def res(p, c):
        return {p + "norm1.weight": 1 + w(c), p + "norm1.bias": w(c), p + "norm2.weight": 1 + w(c), p + "norm2.bias": w(c),
                p + "conv1.weight": w(c, c, 3, 3, 3), p + "conv1.bias": w(c), p + "conv2.weight": w(c, c, 3, 3, 3), p + "conv2.bias": w(c)}

    for i in range(2):
        sd |= res(f"middle_block.{i}.", channels[0])
    k = 0
    for level, c in enumerate(channels):
        for _ in range(2):
            sd |= res(f"blocks.{k}.", c)
            k += 1
        if level < len(channels) - 1:
            sd |= {f"blocks.{k}.conv.weight": w(channels[level + 1] * 8, c, 3, 3, 3), f"blocks.{k}.conv.bias": w(channels[level + 1] * 8)}
            k += 1
    sd |= {"out_layer.0.weight": 1 + w(channels[-1]), "out_layer.0.bias": w(channels[-1]), "out_layer.2.weight": w(1, channels[-1], 3, 3, 3, scale=0.3),
           "out_layer.2.bias": torch.tensor([0.05])}
    return sd


SC_CHANNELS, SC_BLOCKS = (64, 32, 16, 16, 8), (1, 1, 1, 1, 0)


def _sc_vae(gen, out: int, subdiv: bool) -> dict:
    """An SC-VAE decoder in the release's key layout (sparse conv weights [out, 3, 3, 3, in])."""
    import torch

    def w(*s, scale=0.05):
        return torch.randn(*s, generator=gen) * scale

    ch = SC_CHANNELS
    sd = {"from_latent.weight": w(ch[0], 32, scale=0.2), "from_latent.bias": w(ch[0]), "output_layer.weight": w(out, ch[-1], scale=0.5),
          "output_layer.bias": w(out, scale=0.5)}
    for i, c in enumerate(ch):
        for j in range(SC_BLOCKS[i]):
            p = f"blocks.{i}.{j}."
            sd |= {p + "norm.weight": 1 + w(c), p + "norm.bias": w(c), p + "conv.weight": w(c, 3, 3, 3, c), p + "conv.bias": w(c),
                   p + "mlp.0.weight": w(4 * c, c, scale=0.2), p + "mlp.0.bias": w(4 * c), p + "mlp.2.weight": w(c, 4 * c), p + "mlp.2.bias": w(c)}
        if i < len(ch) - 1:
            p, o = f"blocks.{i}.{SC_BLOCKS[i]}.", ch[i + 1]
            sd |= {p + "norm1.weight": 1 + w(c), p + "norm1.bias": w(c), p + "conv1.weight": w(o * 8, 3, 3, 3, c), p + "conv1.bias": w(o * 8),
                   p + "conv2.weight": w(o, 3, 3, 3, o), p + "conv2.bias": w(o)}
            if subdiv:  # mostly the two opposite corner children kept, so the 16x growth stays small on a CPU
                sd |= {p + "to_subdiv.weight": w(8, c, scale=0.02), p + "to_subdiv.bias": torch.tensor([0.5, -0.4, -0.5, -0.5, -0.5, -0.5, -0.4, 0.5])}
    return sd


def _dinov3(folder: Path, seed: int) -> Path:
    import torch
    from safetensors.torch import save_file
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    folder.mkdir(parents=True, exist_ok=True)
    raw = {"model_type": "dinov3_vit", "hidden_size": COND, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 2,
           "patch_size": 16, "num_register_tokens": 4, "image_size": 224, "layer_norm_eps": 1e-5, "rope_theta": 100.0, "pos_embed_rescale": 2.0,
           "query_bias": True, "key_bias": False, "value_bias": True, "proj_bias": True, "mlp_bias": True, "use_gated_mlp": False,
           "layerscale_value": 1.0, "hidden_act": "gelu", "num_channels": 3, "architectures": ["DINOv3ViTModel"]}
    torch.manual_seed(seed)
    model = DINOv3ViTModel(DINOv3ViTConfig(**{k: v for k, v in raw.items() if k not in ("model_type", "architectures")}))
    state = {k.replace("model.layer.", "layer."): v.contiguous() for k, v in model.state_dict().items() if "inv_freq" not in k}
    save_file(state, str(folder / "model.safetensors"), metadata={"format": "pt"})
    (folder / "config.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")
    return folder


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers

    root.mkdir(parents=True, exist_ok=True)
    gen = torch.Generator().manual_seed(seed)
    files = {
        "ss_flow": writers.write_safetensors(root / "ss_flow_img_dit_tiny_bf16.safetensors", _flow(gen, 8, 8), dtype=torch.bfloat16),
        "ss_decoder": writers.write_safetensors(root / "ss_dec_conv3d_tiny_fp16.safetensors", _decoder(gen), dtype=torch.float16),
        "shape_flow": writers.write_safetensors(root / "slat_flow_img2shape_dit_tiny_512_bf16.safetensors", _flow(gen, 32, 32), dtype=torch.bfloat16),
        "tex_flow": writers.write_safetensors(root / "slat_flow_imgshape2tex_dit_tiny_512_bf16.safetensors", _flow(gen, 64, 32), dtype=torch.bfloat16),
        "shape_decoder": writers.write_safetensors(root / "shape_dec_next_dc_tiny_fp16.safetensors", _sc_vae(gen, 7, True), dtype=torch.float16),
        "tex_decoder": writers.write_safetensors(root / "tex_dec_next_dc_tiny_fp16.safetensors", _sc_vae(gen, 6, False), dtype=torch.float16),
        "dinov3": _dinov3(root / "dinov3-vit-tiny", seed),
    }
    files["ss_flow"].with_suffix(".json").write_text(json.dumps({"name": "SparseStructureFlowModel", "args": {"resolution": 4}}), encoding="utf-8")
    return files


def _image():
    import graft as g
    import torch
    from graft_worker import _protocol as p

    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 96), torch.linspace(-1, 1, 80), indexing="ij")
    disc = ((xx * 1.2) ** 2 + yy**2 < 0.5).float()
    rgb = torch.stack([0.8 * disc + 0.1, 0.3 + 0.4 * (xx + 1) / 2, 0.6 - 0.3 * disc], dim=-1)[None]
    return (p.ValueDesc(ty="Image", repr=p.ValueReprInline(value=g.ImageValue(rgb.clamp(0, 1)))),
            p.ValueDesc(ty="Mask", repr=p.ValueReprInline(value=g.MaskValue(disc[None]))))


def _file(path: Path, kind: str, arch: str) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(step: str, role: str) -> dict:
        return {"id": step, "node": "LoadTrellis2Model", "inputs": {"file": _file(files[role], "mesh_model", "trellis2"), "dtype": "auto"}}

    loads = [load("ss_flow", "ss_flow"), load("ss_dec", "ss_decoder"), load("shape_flow", "shape_flow"), load("tex_flow", "tex_flow"),
             load("shape_dec", "shape_decoder"), load("tex_dec", "tex_decoder"),
             {"id": "dino", "node": "LoadDINOv3", "inputs": {"folder": _file(files["dinov3"], "image_encoder", "dinov3")}}]

    def head(seed: int, grid: int = 8) -> list[dict]:
        image, mask = _image()
        return [*loads,
                {"id": "cond", "node": "Trellis2EncodeImage", "inputs": {"encoder": {"$from": "dino.encoder"}, "image": image, "mask": mask,
                                                                          "resolution": 512}},
                {"id": "ss", "node": "Trellis2SparseStructure", "inputs": {"flow": {"$from": "ss_flow.model"}, "decoder": {"$from": "ss_dec.model"},
                                                                           "conditioning": {"$from": "cond.conditioning"}, "seed": 7, "steps": 3,
                                                                           "resolution": grid}},
                {"id": "shape", "node": "Trellis2ShapeLatent", "inputs": {"flow": {"$from": "shape_flow.model"}, "conditioning": {"$from": "cond.conditioning"},
                                                                          "voxels": {"$from": "ss.voxels"}, "seed": seed, "steps": 3}}]

    def full(seed: int) -> list[dict]:
        return [*head(seed),
                {"id": "texture", "node": "Trellis2TextureLatent", "inputs": {"flow": {"$from": "tex_flow.model"}, "conditioning": {"$from": "cond.conditioning"},
                                                                              "shape": {"$from": "shape.latent"}, "seed": seed, "steps": 3}},
                {"id": "mesh", "node": "VoxelsToMesh", "inputs": {"voxels": {"$from": "ss.voxels"}}},
                {"id": "dec_shape", "node": "Trellis2DecodeShape", "inputs": {"decoder": {"$from": "shape_dec.model"}, "latent": {"$from": "shape.latent"}}},
                {"id": "dec_tex", "node": "Trellis2DecodeTexture", "inputs": {"decoder": {"$from": "tex_dec.model"}, "latent": {"$from": "texture.latent"},
                                                                              "shape": {"$from": "dec_shape.ovoxel"}}},
                {"id": "render", "node": "RenderMesh", "inputs": {"mesh": {"$from": "dec_tex.mesh"}, "frames": 2, "width": SIZE, "height": SIZE}},
                {"id": "glb", "node": "Trellis2TexturedMesh", "inputs": {"ovoxel": {"$from": "dec_tex.ovoxel"}, "target_faces": 100, "texture_size": 256}},
                {"id": "cleaned", "node": "CleanMesh", "inputs": {"mesh": {"$from": "dec_tex.mesh"}, "target_faces": 100}}]

    # grid 4: the grown 1024 cells stay near a thousand tokens, so the attention cross-check's math-kernel rerun fits a CPU
    cascade = [*head(11, 4),
               {"id": "grow", "node": "Trellis2UpsampleStructure", "inputs": {"decoder": {"$from": "shape_dec.model"}, "latent": {"$from": "shape.latent"},
                                                                               "resolution": 1024}},
               {"id": "shape_hr", "node": "Trellis2ShapeLatent", "inputs": {"flow": {"$from": "shape_flow.model"}, "conditioning": {"$from": "cond.conditioning"},
                                                                             "voxels": {"$from": "grow.voxels"}, "seed": 11, "steps": 2}}]

    return {"loaders": loads, "full": full(11), "full_seed2": full(12), "cascade": cascade}


def dry(header: dict):
    """The stage's network (or DINOv3's) on meta, sized from the header."""
    from graft_core_dev.tiny.dry import DryReport, dry_load

    from graft_3d.trellis2 import loaders

    shapes = {k: getattr(v, "shape", v) for k, v in header.items()}
    if "embeddings.register_tokens" in shapes:
        return _dry_dino(header, shapes)
    stage = loaders.stage_of(header)
    if stage is None:
        return DryReport(error="not a TRELLIS.2 checkpoint")
    if stage == "ss_decoder":
        from graft_3d.trellis2.ss_vae import SparseStructureDecoder

        return dry_load(header, lambda s: SparseStructureDecoder(loaders.decoder_config(header)))
    if stage in loaders.SC_VAES:
        from graft_3d.trellis2.sc_vae import ScVaeDecoder

        return dry_load(header, lambda s: ScVaeDecoder(loaders.sc_vae_config(header, stage)))
    from graft_3d.trellis2.flow import build

    return dry_load(header, lambda s: build(loaders.flow_config(header, stage)))


def _dry_dino(header: dict, shapes: dict):
    from graft_core_dev.tiny.dry import dry_load
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    hidden = shapes["embeddings.patch_embeddings.weight"][0]
    layers = 1 + max(int(k.split(".")[1]) for k in shapes if k.startswith("layer."))
    cfg = DINOv3ViTConfig(hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=max(1, hidden // 64),
                          intermediate_size=shapes["layer.0.mlp.up_proj.weight"][0], patch_size=shapes["embeddings.patch_embeddings.weight"][-1],
                          num_register_tokens=shapes["embeddings.register_tokens"][1], key_bias="layer.0.attention.k_proj.bias" in shapes)

    def build(_s):
        return DINOv3ViTModel(cfg)

    def convert(s):  # the checkpoint's transformers 4.56 names -> the module's (as dino._rename does at load)
        return {("model." + k if k.startswith("layer.") else k): v for k, v in s.items()}

    return dry_load(header, build, convert)
