"""Harness file of the MiniMax H3-Image family (`python -m graft_core_dev.check_family h3_image`): the transformer on the shared
MiniMax DiT, its sampling, LoRA and edit path.

Tiny files in the published single-file layout (the release's module names, float32 patch projection, output heads and
timestep table): the pruned layout (`adaln_t_table`, 6 PDD heads stored as head 0 plus offsets, as the w4a8 file does), a
w4a8 copy (comfy_quant, the published file's format), a full-layout copy (`time_embedder`, 6 split heads); a 50-layer
tiny Qwen3-VL export (the H3 encoder's layout: no final norm, a vision tower), the tiny H3-Image VAE, and LoRAs in
ai-toolkit's (`diffusion_model.`, lora_A / lora_B) and musubi's (`lora_unet_`, flattened, kohya) layouts. Chains: text to
image on the canvas node (6 steps, one pass) with the resize back, LoRA 0 / 1, the musubi LoRA, the w4a8 and full-layout
files, an edit with two pictures, image to image and a hires pass.

Offline checks beyond check_family (CPU, no weights): `oracle()` compares the network with diffusers'
MiniMaxH3ImageTransformer2DModel on the same tiny weights (text to image and an edit layout from diffusers'
build_image_packed_sequence, every PDD head), the packed positions, the sampler's grid and head choice with diffusers'
6-step loop; `real(path)` dry-loads a real transformer file and reads its head layout.

    python -c "from graft_core_dev.families import h3_image; raise SystemExit(h3_image.oracle())"
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "h3_image"
PLUGIN = "python/plugins/graft-core-nodes"
EXAMPLES = ["examples/h3-image.graft", "examples/h3-image-edit.graft"]
DRY = ("model", "w4a8", "full")
MODEL_FOLDER = "h3-image"
SIZE = 64  # pixels: a 4 x 4 latent, 2 x 2 rows
INPUT: dict[str, Path] = {}

_IMAGE = {"scale.image": (1, SIZE, SIZE, 3)}
SHAPES = {name: _IMAGE for name in ("t2i", "lora0", "lora1", "lora_musubi", "w4a8", "full", "edit", "edit4")}
SHAPES["img2img"] = {"decode2.image": (1, SIZE, SIZE, 3)}
SHAPES["hires"] = {"decode2.image": (1, SIZE * 3 // 2, SIZE * 3 // 2, 3)}
EQUAL = [("t2i", "scale.image", "lora0", "scale.image")]
DIFFERENT = [("t2i", "scale.image", "lora1", "scale.image"), ("t2i", "scale.image", "lora_musubi", "scale.image"),
             ("t2i", "scale.image", "w4a8", "scale.image"), ("t2i", "scale.image", "edit", "scale.image"),
             ("t2i", "scale.image", "full", "scale.image"), ("edit", "scale.image", "edit4", "scale.image")]

# Widths of 256 (the w4a8 rotation group), 128-wide heads (the DiffSynth row maps assume them), a 96-wide patch row.
TINY = dict(layers=2, hidden=256, heads=2, head_dim=128, mlp_hidden=256, refiner_layers=2, patch_dim=96, text_dim=64, out_heads=6,
            rope_freq_dim=16)
TEXT_LAYERS = 50
SIGMAS = (1.0, 0.9675236940383911, 0.8875485062599182, 0.75, 0.5327739119529724, 0.23200887441635132, 0.0)


def tiny_config(pruned: bool = True):
    from graft_core.families.minimax_dit.network import NetConfig

    return NetConfig(**TINY, pruned=pruned, time_width=8 if pruned else 32, time_hidden=64)


def tiny_network(pruned: bool = True):
    from graft_core.families.minimax_dit.network import MiniMaxDiT

    return MiniMaxDiT(tiny_config(pruned))


def tiny_weights(seed: int, pruned: bool = True, residual: bool = True) -> dict:
    """Release-named weights; `residual`: heads 1-5 stored as small offsets of head 0 (the published w4a8 file's layout)."""
    import torch

    torch.manual_seed(seed + (0 if pruned else 11))
    out = {}
    for key, value in tiny_network(pruned).state_dict().items():
        if key.endswith("norm.weight") or key.endswith("_norm.weight"):
            out[key] = 1.0 + torch.randn_like(value) * 0.1
        elif key == "adaln_t_table":
            grid = torch.linspace(0, 1, value.shape[0])[:, None]
            out[key] = torch.cos(grid * torch.arange(1, value.shape[1] + 1)[None] * 3.0) * 0.5
        elif key == "rope.inv_freq":
            out[key] = value.clone()
        elif key.endswith(".bias"):
            out[key] = torch.randn_like(value) * 0.02
        else:
            out[key] = torch.randn_like(value) * (0.6 / max(1, value.shape[-1]) ** 0.5)
    w, b = out["final_layer.video_out.weight"], out["final_layer.video_out.bias"]
    n = TINY["patch_dim"]
    if residual:
        for k in range(1, TINY["out_heads"]):
            w[k * n:(k + 1) * n] *= 0.05
            b[k * n:(k + 1) * n] *= 0.05
    for key in list(out):  # the release's dtypes: float32 patch projection, heads, table, time embedder; bf16 elsewhere
        keep = key.startswith(("video_patch_proj.", "final_layer.video_out.", "time_embedder.", "adaln_t_table", "rope."))
        out[key] = out[key].float() if keep else out[key].to(torch.bfloat16)
    return out


def heads_of(weights: dict, residual: bool = True) -> list[tuple]:
    """The 6 PDD heads (weight, bias) as independent projections."""
    n = TINY["patch_dim"]
    w, b = weights["final_layer.video_out.weight"].float(), weights["final_layer.video_out.bias"].float()
    out = []
    for k in range(TINY["out_heads"]):
        wk, bk = w[k * n:(k + 1) * n], b[k * n:(k + 1) * n]
        if residual and k:
            wk, bk = w[:n] + wk, b[:n] + bk
        out.append((wk, bk))
    return out


def diffusers_names(weights: dict, residual: bool = True) -> dict:
    """The release names in diffusers' MiniMaxH3ImageTransformer2DModel layout (the H3 single-file conversion of diffusers'
    convert_minimax_h3_transformer_checkpoint_to_diffusers, plus the PDD heads as pdd_proj_out.k)."""
    import torch

    out = {}
    for key, value in weights.items():
        if key.startswith("final_layer.video_out.") or key == "rope.inv_freq":
            continue
        new = key
        if new.startswith("blocks."):
            new = "transformer_blocks." + new[len("blocks."):]
        for a, b in (("token_refiner.blocks.", "token_refiner.refiner_blocks."), ("time_embedder.proj_in.", "time_embedder.linear_1."),
                     ("time_embedder.proj_out.", "time_embedder.linear_2."), ("video_patch_proj.", "proj_in."),
                     ("condition_proj.", "context_embedder."), ("final_layer.norm.", "norm_out.norm."),
                     ("final_layer.adaln_proj.linear.", "norm_out.linear."), (".attn.q_norm.", ".attn.norm_q."),
                     (".attn.k_norm.", ".attn.norm_k."), (".attn.out_proj.", ".attn.to_out.0."), (".mlp.fc1.", ".ff.net.0.proj."),
                     (".mlp.fc2.", ".ff.net.2.")):
            new = new.replace(a, b)
        if new.endswith(".attn.qkv_proj.weight"):
            q, k, v = value.chunk(3, dim=0)
            for name, part in (("to_q", q), ("to_k", k), ("to_v", v)):
                out[new.replace("qkv_proj", name)] = part
            continue
        if new.endswith(".ff.net.0.proj.weight"):
            gate, val = value.chunk(2, dim=0)
            value = torch.cat([val, gate], dim=0)
        out[new] = value
    for k, (w, b) in enumerate(heads_of(weights, residual)):
        out[f"pdd_proj_out.{k}.weight"], out[f"pdd_proj_out.{k}.bias"] = w, b
    return out


def tiny_text_model(seed: int):
    """A Qwen3-VL of tiny width with the H3 export's depth (50 layers read) and a 24-block vision tower with the 32B
    release's deepstack pattern (so the tower builds from the header)."""
    import torch
    import transformers

    from graft_core.configs import load_config

    raw = load_config("qwen3-vl")
    text = dict(raw["text_config"])
    text.update(hidden_size=64, intermediate_size=128, num_hidden_layers=TEXT_LAYERS + 1, num_attention_heads=4, num_key_value_heads=2,
                head_dim=16, vocab_size=151936, use_cache=False)
    text["rope_scaling"] = {**text.get("rope_scaling", {}), "mrope_section": [4, 2, 2]}
    for key in ("architectures", "torch_dtype", "dtype", "transformers_version", "model_type"):
        text.pop(key, None)
    vision = {"depth": 24, "hidden_size": 64, "intermediate_size": 96, "num_heads": 1, "out_hidden_size": 64, "patch_size": 16,
              "temporal_patch_size": 2, "spatial_merge_size": 2, "num_position_embeddings": 64, "deepstack_visual_indexes": [5, 11, 17],
              "hidden_act": "gelu_pytorch_tanh"}
    cfg = transformers.Qwen3VLConfig(text_config=text, vision_config=vision, image_token_id=151655, video_token_id=151656,
                                     vision_start_token_id=151652, vision_end_token_id=151653)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    model = transformers.Qwen3VLForConditionalGeneration(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.normal_(1.0, 0.1) if name.endswith("norm.weight") else p.normal_(0.0, 0.08)
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16)
    return model.eval()


def tiny_text_files(root: Path, seed: int) -> Path:
    from graft_core_dev.families.h3_text import export_like

    return export_like(tiny_text_model(seed), root / "tiny-qwen3vl-h3-50l.safetensors", TEXT_LAYERS)


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import numpy as np
    import torch
    from PIL import Image

    from graft_core_dev.families import h3 as h3_harness
    from graft_core_dev.tiny import writers

    h3_harness._ordered()
    meta = {"config": json.dumps({"transformer": {"pdd_steps": 6, "pdd_sigmas": list(SIGMAS)}})}
    weights = tiny_weights(seed)
    linears = [k[: -len(".weight")] for k, v in weights.items() if k.endswith(".weight") and v.ndim == 2 and k.startswith("blocks.")
               and not k.endswith("adaln_proj.linear.weight")]
    files = {
        "model": writers.write_safetensors(root / "tiny_minimax_h3_image.safetensors", weights, metadata=meta),
        "w4a8": writers.write_quantized(root / "tiny_minimax_h3_image_w4a8.safetensors", weights, "w4a8", layers=linears, style="comfy_quant"),
        "full": writers.write_safetensors(root / "tiny_minimax_h3_image_full.safetensors", tiny_weights(seed, pruned=False, residual=False),
                                          metadata=meta),
    }
    files["text"] = tiny_text_files(root, seed)
    _video, image_vae, _audio = h3_harness.modules(seed)
    files["vae"] = writers.write_safetensors(root / "tiny_h3_image_vae_fp16.safetensors",
                                             {k: v for k, v in image_vae.state_dict().items() if not k.startswith("latents_")},
                                             dtype=torch.float16)
    gen = torch.Generator().manual_seed(seed + 1)
    targets = {"blocks.0.attn.qkv_proj": (3 * 256, 256), "blocks.1.mlp.fc1": (512, 256), "blocks.0.adaln_proj.linear": (6 * 256 * 3, 8),
               "token_refiner.blocks.0.attn.out_proj": (256, 256), "final_layer.video_out": (576, 256)}
    aitk, musubi = {}, {}
    for module, (out_dim, in_dim) in targets.items():
        down, up = torch.randn(4, in_dim, generator=gen) * 0.1, torch.randn(out_dim, 4, generator=gen) * 0.1
        aitk[f"diffusion_model.{module}.lora_A.weight"], aitk[f"diffusion_model.{module}.lora_B.weight"] = down, up
        flat = "lora_unet_" + module.replace(".", "_")
        musubi[f"{flat}.lora_down.weight"], musubi[f"{flat}.lora_up.weight"] = down * 0.5, up
        musubi[f"{flat}.alpha"] = torch.tensor(4.0)
    files["lora"] = writers.write_safetensors(root / "tiny_h3_image_lora_aitk.safetensors", aitk, dtype=torch.bfloat16)
    files["lora_musubi"] = writers.write_safetensors(root / "tiny_h3_image_lora_musubi.safetensors", musubi, dtype=torch.bfloat16)
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    INPUT["picture"] = root.parent / "input" / "picture.png"
    INPUT["picture"].parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(np.stack([xx * 4, yy * 4, (xx + yy) * 2], -1) + rng.integers(0, 32, (SIZE, SIZE, 3)), 0, 255).astype(np.uint8)).save(INPUT["picture"])
    INPUT["picture2"] = root.parent / "input" / "picture2.png"
    Image.fromarray(rng.integers(0, 255, (48, 80, 3)).astype(np.uint8)).save(INPUT["picture2"])
    return files


def _file(path: Path, kind: str, arch: str = NAME) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model") -> list[dict]:
        return [{"id": "load", "node": "LoadMiniMaxH3ImageModel", "inputs": {"file": _file(files[role], "diffusion_model"), "weight_dtype": "auto",
                                                                       "memory_mode": "auto"}},
                {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": _file(files["text"], "text_encoder", "-"), "family": NAME,
                                                                   "weight_dtype": "auto", "device": "cpu", "vision": "auto"}},
                {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae"), "dtype": "fp32"}},
                {"id": "cond", "node": "TextEncodeMiniMaxH3Image", "inputs": {"clip": {"$from": "te.clip"}, "text": "a red fox in snow"}},
                {"id": "canvas", "node": "MiniMaxH3ImageCanvas", "inputs": {"width": SIZE, "height": SIZE, "min_megapixels": 0.001, "batch": 1}}]

    def sample(sid: str, model: str, latent: str, *, cond: str = "cond.conditioning", steps: int = 6, denoise: float = 1.0, seed: int = 7) -> dict:
        return {"id": sid, "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": cond}, "latent": {"$from": latent},
                                                        "seed": seed, "steps": steps, "cfg": 1.0, "sampler": "euler", "scheduler": "simple",
                                                        "denoise": denoise}}

    def decode(did: str, latent: str) -> dict:
        return {"id": did, "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": latent}, "tiled": False,
                                                          "tile_size": 512, "overlap": 64}}

    scale = {"id": "scale", "node": "ImageScale", "inputs": {"image": {"$from": "decode.image"}, "mode": "to_size", "width": {"$from": "canvas.width"},
                                                             "height": {"$from": "canvas.height"}, "method": "lanczos"}}

    def lora(strength: float, role: str = "lora") -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files[role], "lora"),
                                                             "strength_model": strength, "strength_clip": 0.0}}

    plain = [sample("sample", "load.model", "canvas.latent"), decode("decode", "sample.latent"), scale]
    with_lora = [sample("sample", "lora.model", "canvas.latent"), decode("decode", "sample.latent"), scale]
    pics = [{"id": "pic", "node": "LoadImage", "inputs": {"file": {"path": str(INPUT["picture"])}}},
            {"id": "pic2", "node": "LoadImage", "inputs": {"file": {"path": str(INPUT["picture2"])}}},
            {"id": "edit", "node": "TextEncodeMiniMaxH3ImageEdit", "inputs": {"clip": {"$from": "te.clip"}, "vae": {"$from": "vae.vae"},
                                                                             "text": "put the fox from Picture 1 on the texture of Picture 2",
                                                                             "image_1": {"$from": "pic.image"}, "image_2": {"$from": "pic2.image"}}}]
    # Four pictures, as the H3 Image to Splat anchors use (three views and a guide still).
    pics4 = [*pics[:2], {**pics[2], "inputs": {**pics[2]["inputs"], "text": "Picture 1, Picture 2 and Picture 3 show the fox; redraw Picture 4",
                                               "image_3": {"$from": "pic.image"}, "image_4": {"$from": "pic2.image"}}}]
    second = [{"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "decode.image"}, "tiled": False,
                                                            "tile_size": 512}},
              sample("sample2", "load.model", "enc.latent", denoise=0.6, seed=8), decode("decode2", "sample2.latent")]
    hires = [{"id": "up", "node": "LatentUpscale", "inputs": {"latent": {"$from": "sample.latent"}, "method": "bicubic", "mode": "by_factor",
                                                              "factor": 1.5}},
             sample("sample2", "load.model", "up.latent", denoise=0.5, seed=8), decode("decode2", "sample2.latent")]
    return {
        "t2i": [*load(), *plain],
        "lora0": [*load(), lora(0.0), *with_lora],
        "lora1": [*load(), lora(1.0), *with_lora],
        "lora_musubi": [*load(), lora(1.0, "lora_musubi"), *with_lora],
        "w4a8": [*load("w4a8"), *plain],
        "full": [*load("full"), *plain],
        "edit": [*load(), *pics, sample("sample", "load.model", "canvas.latent", cond="edit.conditioning"), decode("decode", "sample.latent"), scale],
        "edit4": [*load(), *pics4, sample("sample", "load.model", "canvas.latent", cond="edit.conditioning"), decode("decode", "sample.latent"), scale],
        "img2img": [*load(), *plain, *second],
        "hires": [*load(), *plain, *hires],
    }


def dry(header: dict):
    """The network on meta, sized from the header (quantised layers at their logical shapes), against the file's keys."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_core.families.minimax_dit.network import SKIPPED, MiniMaxDiT, config_from

    def build(shapes):
        return MiniMaxDiT(config_from({k: tuple(v) for k, v in shapes.items()}))

    def convert(shapes):
        return {k: tuple(v) for k, v in shapes.items() if not k.endswith(SKIPPED)}

    return dry_load({k: v for k, v in header.items() if not k.endswith(SKIPPED)}, build, convert)


def real(path: str) -> list[str]:
    """A real transformer file: inspect, dry load of its header, the head layout from its output-head norms (reads only
    final_layer.video_out)."""
    import torch
    from safetensors import safe_open

    from graft_core.families.h3_image.inspect import inspect
    from graft_core.families.minimax_dit.network import head_layout
    from graft_core.loading.state_dict import read_header

    info = inspect(path)
    report = dry(read_header(path)[0])
    with safe_open(str(path), framework="pt", device="cpu") as f:
        w = f.get_tensor(info.prefix + "final_layer.video_out.weight").to(torch.float32)
    n = info.config.patch_dim
    norms = [round(float(w[k * n:(k + 1) * n].norm()), 3) for k in range(info.config.out_heads)]
    return [f"{Path(path).name}: {info.config}", f"storage {info.storage} ({info.quant}), sigmas {info.sigmas}",
            f"dry load: {report.summary()}", f"output head norms {norms} -> layout {head_layout(w, n)}"]


# -- offline oracle ---------------------------------------------------------------------------------------------------


def _ref_model(pruned_free: bool = True):
    from diffusers.models.transformers.transformer_minimax_h3_image import MiniMaxH3ImageTransformer2DModel

    t = TINY
    return MiniMaxH3ImageTransformer2DModel(num_attention_heads=t["heads"], attention_head_dim=t["head_dim"], hidden_size=t["hidden"],
                                            num_layers=t["layers"], num_refiner_layers=t["refiner_layers"], ffn_dim=t["mlp_hidden"],
                                            in_channels=24, text_dim=t["text_dim"], time_embed_hidden_dim=64, time_embed_dim=32,
                                            rope_freq_dim=t["rope_freq_dim"], num_pdd_heads=t["out_heads"]).eval()


def oracle(seed: int = 0) -> int:
    """The network vs diffusers on tiny weights (full layout: diffusers has no pruned table), the packed positions, and the
    sampler's grid and head choice."""
    import dataclasses

    import torch
    from diffusers.modular_pipelines.minimax_h3_image.before_denoise import build_image_packed_sequence, patchify_video_latents

    from graft_core.families.h3_image import adapter as A
    from graft_core.families.minimax_dit.network import MiniMaxDiT, place_fp32
    from graft_core.sampling.guidance import output_head
    from graft_core.sampling.model_sampling import FlowSchedule
    from graft_core.sampling.schedulers import make_sigmas

    lines, problems = [], []
    weights = tiny_weights(seed, pruned=False, residual=True)
    ref = _ref_model()
    ref.load_state_dict({k: v.float() for k, v in diffusers_names(weights).items()}, strict=True)
    ours = MiniMaxDiT(tiny_config(pruned=False)).eval()
    ours.load_state_dict({k: v.float() for k, v in weights.items()}, strict=True)
    ours.head_layout = "residual"
    ours.compute_dtype = torch.float32
    gen = torch.Generator().manual_seed(seed + 3)
    length, h, w = 7, 6, 8
    text = torch.randn(1, length, TINY["text_dim"], generator=gen)
    x = torch.randn(1, 24, h, w, generator=gen)
    refs = [torch.randn(1, 24, 4, 10, generator=gen), torch.randn(1, 24, 8, 6, generator=gen)]
    for case, grids, tags in (("t2i", [], torch.ones(length, dtype=torch.long)),
                              ("edit", [tuple(r.shape[-2:]) for r in refs], torch.tensor([1, 1, 0, 0, 0, 1, 1]))):
        pos_ref, tag_ref, img_idx, txt_idx, n_ref = build_image_packed_sequence(tags, grids, h, w, (1, 2, 2), 0)
        pos = A.positions(length, [*grids, (h, w)])
        same_pos = torch.equal(pos, pos_ref)
        lines.append(f"{case}: positions == diffusers build_image_packed_sequence (float64, bit-identical): {same_pos}")
        if not same_pos:
            problems.append(f"{case}: positions differ by {float((pos - pos_ref).abs().max())}")
        rows_ref = [patchify_video_latents(r[:, :, None], (1, 2, 2)) for r in refs[:len(grids)]] + [patchify_video_latents(x[:, :, None], (1, 2, 2))]
        rows = torch.cat([A.patchify(r) for r in refs[:len(grids)]] + [A.patchify(x)], dim=1)
        if not torch.equal(rows[0], torch.cat(rows_ref)):
            problems.append(f"{case}: patchify differs from diffusers")
        for sigma in (1.0, 0.75, 0.232):
            t = 1.0 - sigma
            row_t = torch.full((pos.shape[0],), t, dtype=torch.float32)
            row_t[length:length + n_ref] = 0.999
            uniq, index = torch.unique(row_t, sorted=True, return_inverse=True)
            tags_all = torch.cat([tags, torch.zeros(pos.shape[0] - length, dtype=torch.long)])
            for head in range(TINY["out_heads"]):
                with torch.inference_mode():
                    want = ref(rows, text, uniq, index, tag_ref, pos_ref, img_idx, txt_idx, head, return_dict=False)[0][:, n_ref:]
                    got = ours(rows, text, uniq, index, tags_all, pos, out_rows=h * w // 4, head=head)
                err = float((got - want).abs().max() / want.abs().max())
                if not err < 1e-5:
                    problems.append(f"{case} sigma {sigma} head {head}: rel err {err:.3g}")
            lines.append(f"{case} sigma {sigma}: network == diffusers MiniMaxH3ImageTransformer2DModel for all 6 heads (fp32, rel err < 1e-5)")
        # the adapter (data-ward velocity negated, positions and tags from the entry and its references)
        from types import SimpleNamespace

        from graft_core.conditioning import references

        extras = {A.TAGS_KEY: tags}
        entry = SimpleNamespace(cross_attn=text, extras=extras)
        if grids:
            import graft as g

            cond = g.ConditioningValue(arch="h3_image", entries=[g.CondEntry(cross_attn=text, extras=extras)])
            for r in refs:
                cond = references.add(cond, r)
            entry = cond.entries[0]
        adapter = A.H3ImageAdapter(ours, torch.device("cpu"), {"compute_dtype": "fp32"})
        with torch.inference_mode():
            got = adapter(x, torch.tensor(0.75), [entry], {"output_head": 3})
            noised = [0.999 * r + (1.0 - torch.tensor(0.999)) * A.reference_noise(r, i) for i, r in enumerate(refs[:len(grids)])]
            rows_n = torch.cat([A.patchify(r) for r in noised] + [A.patchify(x)], dim=1)
            row_t = torch.full((pos.shape[0],), 0.25, dtype=torch.float32)
            row_t[length:length + n_ref] = 0.999
            uniq, index = torch.unique(row_t, sorted=True, return_inverse=True)
            want = -A.unpatchify(ref(rows_n, text, uniq, index, tag_ref, pos_ref, img_idx, txt_idx, 3, return_dict=False)[0][:, n_ref:], h, w)
        err = float((got - want).abs().max() / want.abs().max())
        lines.append(f"{case}: adapter == -diffusers velocity at sigma 0.75, head 3 (rel err {err:.2g})")
        if not err < 1e-5:
            problems.append(f"{case}: adapter rel err {err:.3g}")
    # the sampler's grid and heads == diffusers' fixed loop
    ms = FlowSchedule(None, saved=list(SIGMAS))
    sig = make_sigmas(ms, "simple", 6)
    heads = [output_head(SIGMAS, float(s)) for s in sig[:-1]]
    ok = torch.allclose(sig, torch.tensor(SIGMAS, dtype=sig.dtype)) and heads == list(range(6))
    lines.append(f"6-step grid {[round(float(s), 4) for s in sig]} heads {heads}: {ok}")
    if not ok:
        problems.append("the sampler's grid or head order differs from the release's 6-step loop")
    # the pruned table rule reproduces the full modulation when the table holds the full layout's silu(temb) on its grid
    full = ours
    grid = torch.linspace(0, 1, 1025)
    with torch.inference_mode():
        table = full.time_features(grid)
    lines.append(f"pruned table of width {table.shape[1]} from the full time embedder: rows at t = i / 1024")
    weights_p = {k: v for k, v in weights.items() if not k.startswith("time_embedder.")}
    weights_p["adaln_t_table"] = table
    pruned = MiniMaxDiT(dataclasses.replace(tiny_config(pruned=True), time_width=32)).eval()
    pruned.load_state_dict({k: v.float() for k, v in weights_p.items()}, strict=True)
    pruned.head_layout, pruned.compute_dtype = "residual", torch.float32
    pos = A.positions(length, [(h, w)])
    for t in (0.0, 0.25, 1.0):
        uniq = torch.tensor([t])
        index = torch.zeros(pos.shape[0], dtype=torch.long)
        tags_all = torch.cat([torch.ones(length, dtype=torch.long), torch.zeros(h * w // 4, dtype=torch.long)])
        rows = A.patchify(x)
        with torch.inference_mode():
            a = full(rows, text, uniq, index, tags_all, pos, out_rows=h * w // 4, head=2)
            b = pruned(rows, text, uniq, index, tags_all, pos, out_rows=h * w // 4, head=2)
        err = float((a - b).abs().max() / a.abs().max())
        lines.append(f"pruned (table) == full at t {t} on the grid: rel err {err:.2g}")
        if not err < 1e-5:
            problems.append(f"pruned table at t {t}: rel err {err:.3g}")
    _ = place_fp32
    print("\n".join(lines + [f"PROBLEM {p}" for p in problems]))
    print("h3_image oracle:", "OK" if not problems else f"{len(problems)} problems")
    return 1 if problems else 0
