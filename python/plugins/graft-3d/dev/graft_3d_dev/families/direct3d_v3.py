"""Harness of Direct3D-V3 for `python -m graft_core_dev.check_family direct3d_v3` (dev-only; the toy family is the reference).

Tiny random stage files in the layouts the loader takes: Comfy-Org's single files (bf16, the stage in the name) for 512 and
1024, the release's float32 `model.safetensors` under `model.` (as a wrapped single file) for 1536, and a tiny DINOv3 with a
gated MLP and 8 layers (transformers 4.56 names). The coarse mesh is a thin needle, so the 512 and 1024 grids hold a few hundred
patches. Chains: the loader with all three stages; load -> refine at 1024 (two stages) -> render, twice with other seeds; and
the 512 stage alone (a stage at 1536 is the same code on a finer grid, too large a mesh for a CPU check). `dry` dry-loads the captured headers (`$GRAFT_SCRATCH_DIR/headers/direct3d_v3/`: the 1.1 bf16 and fp32 stages, the
1.0 fp16 and fp32 stages, the int8 file and the DINOv3 ViT-H+ file).
"""

from __future__ import annotations

from pathlib import Path

NAME = "direct3d_v3"
PLUGIN = "python/plugins/graft-3d"
EXAMPLES: list[str] = []  # the example also needs Qwen-Image 2.1 and TRELLIS.2 files; its template is checked by the template tests
MODEL_FOLDER = "mesh_models"
DRY = ("stage_512", "stage_1536", "encoder")
SIZE = 64
SHAPES = {name: {"render.image": (2, SIZE, SIZE, 3), "render.mask": (2, SIZE, SIZE)} for name in ("full", "full_seed2")}
DIFFERENT = [("full", "refine.mesh", "full_seed2", "refine.mesh")]
EQUAL: list = []
HIDDEN, DINO = 32, 16


def _stage(seed: int) -> dict:
    import torch

    from graft_3d.direct3d.dit import DitConfig, SparseDiT

    torch.manual_seed(seed)
    net = SparseDiT(DitConfig(hidden_size=HIDDEN, context_dim=4 * DINO, depth=3, num_heads=2, patch_size=8, decoder_hidden_size=2,
                              num_decoder_blocks=1))
    gen = torch.Generator().manual_seed(seed + 1)
    out = {}
    for k, v in net.state_dict().items():
        if "norm" in k and k.endswith("weight"):
            out[k] = 1 + 0.05 * torch.randn(v.shape, generator=gen)
        else:
            out[k] = 0.2 * torch.randn(v.shape, generator=gen)
    return out


def _encoder(seed: int) -> dict:
    import torch
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    torch.manual_seed(seed)
    model = DINOv3ViTModel(DINOv3ViTConfig(hidden_size=DINO, intermediate_size=32, num_hidden_layers=8, num_attention_heads=1, patch_size=16,
                                           num_register_tokens=4, rope_theta=100.0, pos_embed_rescale=2.0, key_bias=False, use_gated_mlp=True,
                                           hidden_act="silu"))
    return {k.replace("model.layer.", "layer."): v.contiguous() for k, v in model.state_dict().items() if "inv_freq" not in k}


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core_dev.tiny import writers

    root.mkdir(parents=True, exist_ok=True)
    wrapped = {f"model.{k}": v for k, v in _stage(seed + 30).items()}
    return {
        "stage_512": writers.write_safetensors(root / "direct3d_v3_tiny_512_bf16.safetensors", _stage(seed + 10), dtype=torch.bfloat16),
        "stage_1024": writers.write_safetensors(root / "direct3d_v3_tiny_1024_bf16.safetensors", _stage(seed + 20), dtype=torch.bfloat16),
        "stage_1536": writers.write_safetensors(root / "model.safetensors", wrapped, dtype=torch.float32),
        "encoder": writers.write_safetensors(root / "dino_v3_vit_h_tiny.safetensors", _encoder(seed), dtype=torch.float32),
    }


def _inputs():
    """A picture with its mask, and the coarse mesh: a thin needle along y (a long four-sided prism)."""
    import graft as g
    import torch
    from graft_worker import _protocol as p

    from graft_3d.mesh.mesh import Mesh

    yy, xx = torch.meshgrid(torch.linspace(-1, 1, 96), torch.linspace(-1, 1, 64), indexing="ij")
    rod = ((xx.abs() < 0.15) & (yy.abs() < 0.9)).float()
    rgb = torch.stack([0.7 * rod + 0.2, 0.3 + 0.3 * (yy + 1) / 2, 0.5 - 0.2 * rod], dim=-1)[None]
    w = 0.002
    v = torch.tensor([[x, y, z] for y in (-1.0, 1.0) for x, z in ((-w, -w), (w, -w), (w, w), (-w, w))])
    side = [[a, b, b + 4] for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))] + [[a, b + 4, a + 4] for a, b in ((0, 1), (1, 2), (2, 3), (3, 0))]
    faces = torch.tensor([*side, [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7]])
    return (p.ValueDesc(ty="Image", repr=p.ValueReprInline(value=g.ImageValue(rgb.clamp(0, 1)))),
            p.ValueDesc(ty="Mask", repr=p.ValueReprInline(value=g.MaskValue(rod[None]))),
            p.ValueDesc(ty="Opaque<graft.mesh3d.mesh>", repr=p.ValueReprInline(value=Mesh(v, faces, up="y", name="needle"))))


def _file(path: Path, kind: str = "mesh_model", arch: str = "direct3d_v3") -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    image, mask, mesh = _inputs()

    def load(*stages: int) -> dict:
        inputs = {f"stage_{r}": _file(files[f"stage_{r}"]) for r in stages}
        return {"id": "load", "node": "LoadDirect3DV3", "inputs": {**inputs, "encoder": _file(files["encoder"], "image_encoder", "dinov3"),
                                                                   "dtype": "auto"}}

    def refine(resolution: int, seed: int) -> dict:
        return {"id": "refine", "node": "Direct3DV3Refine", "inputs": {"model": {"$from": "load.model"}, "image": image, "mask": mask, "mesh": mesh,
                                                                       "resolution": resolution, "seed": seed, "steps_512": 2, "steps_1024": 2,
                                                                       "steps_1536": 1, "max_tokens": 4000}}

    def full(seed: int) -> list[dict]:
        return [load(512, 1024), refine(1024, seed),
                {"id": "render", "node": "RenderMesh", "inputs": {"mesh": {"$from": "refine.mesh"}, "frames": 2, "width": SIZE, "height": SIZE}}]

    return {"loaders": [load(512, 1024, 1536)], "full": full(11), "full_seed2": full(12), "one_stage": [load(512), refine(512, 5)]}


def dry(header: dict):
    """A stage's network or the DINOv3 encoder, on meta, sized from the header."""
    from graft_core_dev.tiny.dry import DryReport, dry_load

    from graft_3d.direct3d import encoder, loaders
    from graft_3d.direct3d.dit import SparseDiT

    shapes = {k: getattr(v, "shape", v) for k, v in header.items()}
    if "embeddings.register_tokens" in shapes:
        cfg = encoder.config_of(shapes)

        def build_enc(_s):
            from transformers import DINOv3ViTConfig, DINOv3ViTModel

            return DINOv3ViTModel(DINOv3ViTConfig(**cfg))

        import torch

        with torch.device("meta"):
            nested = any(k.startswith("model.") for k in build_enc(None).state_dict())
        return dry_load(header, build_enc, lambda s: {("model." + k if nested and k.startswith("layer.") else k): v for k, v in s.items()})
    prefix = loaders.prefix_of(shapes)
    if prefix is None:
        return DryReport(error="not a Direct3D-V3 stage file")
    part = {k[len(prefix):]: v for k, v in shapes.items() if k.startswith(prefix)}
    if any(k.endswith(".weight_scale") for k in part):
        return DryReport(error="int8 (convrot) checkpoint: refused by the loader with a sentence")
    cfg = loaders.config_of(part)
    return dry_load(header, lambda _s: SparseDiT(cfg), lambda s: {k[len(prefix):]: v for k, v in s.items()})
