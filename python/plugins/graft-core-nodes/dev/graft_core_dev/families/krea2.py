"""Harness file of the Krea 2 family (families/krea2): a tiny transformer in the original names (bf16, a scaled-fp8 copy
in the release's metadata style, a diffusers-layout copy), a tiny 36-layer Qwen3-VL text encoder (the recipe taps hidden
states up to 35), a tiny Qwen-Image VAE, LoRAs in the published Turbo LoRA's layout (`diffusion_model.`, lora_down /
lora_up / alpha, `diff_b`) and ai-toolkit's (`base_model.model.`, lora_A / lora_B), and the chains: Turbo text to
image, Raw with guidance, LoRA 0 / 1, the ai-toolkit LoRA, the fp8 and diffusers copies, image to image and a hires pass;
reference editing (a tiny Qwen3-VL-4B-shaped encoder with a vision tower): the grounded instruction with and without a
reference, two references, boost, beside, and Raw guidance with an ungrounded-reference negative (it shares the
positive's references) against a negative that carries them.

Offline checks beyond check_family (CPU, no weights): `oracle()` compares the network with diffusers'
Krea2Transformer2DModel and the text recipe with Krea2Pipeline.get_text_hidden_states on tiny weights;
`lora_mapping(model, lora)` maps a real LoRA onto the network built from a real transformer header.

    python -c "from graft_core_dev.families import krea2; raise SystemExit(krea2.oracle())"
"""

from __future__ import annotations

import os
from pathlib import Path

NAME = "krea2"
PLUGIN = "python/plugins/graft-core-nodes"
# examples/krea-2-raw-turbo-lora.graft is not validated here: the registry gives Krea 2 LoRA files no arch yet (Rust
# detect_adapter, SM11), so its LoRA slot finds no file.
EXAMPLES = ["examples/krea-2-turbo.graft"]
DRY = ("model", "fp8", "diffusers")
MODEL_FOLDER = "krea2"
SIZE = 64  # pixels: an 8 x 8 latent, 4 x 4 tokens

_IMAGE = {"decode.image": (1, SIZE, SIZE, 3)}
SHAPES = {name: _IMAGE for name in ("turbo", "raw_cfg", "lora0", "lora1", "lora_aitk", "fp8", "fp8_lora1", "diffusers")}
SHAPES["img2img"] = {"decode2.image": (1, SIZE, SIZE, 3)}
EDITS = ("edit", "edit_text_only", "edit_two", "edit_boost", "edit_beside", "edit_cfg", "edit_cfg_negref")
SHAPES.update({name: {"decode3.image": (1, SIZE, SIZE, 3)} for name in EDITS})
SHAPES["hires"] = {"decode2.image": (1, SIZE * 3 // 2, SIZE * 3 // 2, 3)}
EQUAL = [("turbo", "decode.image", "lora0", "decode.image"), ("turbo", "decode.image", "diffusers", "decode.image"),
         ("edit_cfg", "decode3.image", "edit_cfg_negref", "decode3.image")]
DIFFERENT = [("turbo", "decode.image", "lora1", "decode.image"), ("turbo", "decode.image", "raw_cfg", "decode.image"),
             ("turbo", "decode.image", "fp8", "decode.image"), ("turbo", "decode.image", "lora_aitk", "decode.image"),
             ("fp8", "decode.image", "fp8_lora1", "decode.image"),
             *[("edit", "decode3.image", other, "decode3.image") for other in ("edit_text_only", "edit_two", "edit_boost", "edit_beside")]]
SPARSE = {"lora": {"kind": "lora"}}

_TINY = dict(layers=2, inner=256, head_dim=128, kv_heads=1, mlp_hidden=512, in_channels=64, time_dim=256, text_dim=64, text_layers=12,
             text_head_dim=16, text_kv_heads=2, text_mlp_hidden=128, layerwise_blocks=2, refiner_blocks=2)
TEXT_LAYERS = 36


def tiny_config():
    from graft_core.families.krea2.network import NetConfig

    return NetConfig(**_TINY)


def tiny_network():
    from graft_core.families.krea2.network import Krea2Transformer

    return Krea2Transformer(tiny_config())


def tiny_weights(seed: int) -> dict:
    import torch

    torch.manual_seed(seed)
    out = {}
    for key, value in tiny_network().state_dict().items():
        if key.endswith(".scale") or key.endswith(".lin"):  # zero-centred norms, modulation tables
            out[key] = torch.randn_like(value) * 0.1
        elif key.endswith(".bias"):
            out[key] = torch.randn_like(value) * 0.02
        else:
            out[key] = torch.randn_like(value) * (0.6 / max(1, value.shape[-1]) ** 0.5)
    return out


def diffusers_names(weights: dict) -> dict:
    """The original names in diffusers' layout (diffusers' own convert_krea2_transformer_checkpoint_to_diffusers)."""
    from diffusers.loaders.single_file_utils import convert_krea2_transformer_checkpoint_to_diffusers

    return convert_krea2_transformer_checkpoint_to_diffusers(dict(weights))


def tiny_text_encoder(seed: int):
    """A Qwen3-VL text model of tiny width but the real depth, so the recipe's taps 2 ... 35 exist."""
    import torch
    import transformers

    from graft_core_dev.text_check import tiny_config as text_config

    cfg = text_config("qwen3_vl")
    cfg.num_hidden_layers = TEXT_LAYERS
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = [cfg.layer_types[0]] * TEXT_LAYERS
    torch.manual_seed(seed)
    model = transformers.Qwen3VLTextModel(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.normal_(1.0, 0.1) if name.endswith("norm.weight") else p.normal_(0.0, 0.08)
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16)
    return model.eval()


def tiny_vl_encoder(seed: int):
    """Qwen3-VL with the tiny text model of `tiny_text_encoder` (real depth) and a tiny vision tower (vision_check's)."""
    import torch
    import transformers

    from graft_core.configs import load_config
    from graft_core.text.load import fit_mrope
    from graft_core.text.vision.towers import TOKEN_KEYS, VL_CLASSES
    from graft_core_dev.text_check import tiny_config as text_config

    tcfg = text_config("qwen3_vl")
    tcfg.num_hidden_layers = TEXT_LAYERS
    if getattr(tcfg, "layer_types", None):
        tcfg.layer_types = [tcfg.layer_types[0]] * TEXT_LAYERS
    text = tcfg.to_dict()
    vendor = load_config(VL_CLASSES["qwen3_vl"][2])
    src = (vendor.get("text_config", vendor).get("rope_parameters") or vendor.get("text_config", vendor).get("rope_scaling") or {})
    if isinstance(text.get("rope_parameters"), dict) and "mrope_section" in src:
        text["rope_parameters"] = {**text["rope_parameters"], "mrope_section": list(src["mrope_section"])}
    fit_mrope(text, text["head_dim"] if text.get("head_dim") else text["hidden_size"] // text["num_attention_heads"])
    vis = dict(depth=24, hidden_size=64, intermediate_size=96, num_heads=1, out_hidden_size=text["hidden_size"], patch_size=16,
               temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=64, deepstack_visual_indexes=[5, 11, 17],
               hidden_act="gelu_pytorch_tanh")
    model_cls, config_cls, _folder = VL_CLASSES["qwen3_vl"]
    cfg = getattr(transformers, config_cls)(text_config=text, vision_config=vis, **{k: vendor[k] for k in TOKEN_KEYS if k in vendor})
    for c in (cfg, cfg.text_config, cfg.vision_config):
        c._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    model = getattr(transformers, model_cls)(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.normal_(1.0, 0.1) if name.endswith(("norm.weight", "norm1.weight", "norm2.weight")) else p.normal_(0.0, 0.08)
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16)
    return model.eval()


def write_vl(model, path: Path) -> Path:
    from graft_core_dev.tiny.writers import write_safetensors

    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    out = {f"model.{k}": v for k, v in state.items() if k.startswith(("language_model.", "visual."))}
    out["lm_head.weight"] = state["language_model.embed_tokens.weight"].clone()
    return write_safetensors(path, out)


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import torch

    from graft_core.components.vae import wan
    from graft_core_dev.tiny import writers

    weights = tiny_weights(seed)
    linears = [k[: -len(".weight")] for k in weights if k.endswith(".weight") and weights[k].ndim == 2
               and (k.startswith("blocks.") or k.startswith("txtfusion.")) and not k.endswith("projector.weight")]
    files = {
        "model": writers.write_safetensors(root / "tiny-krea2-turbo.safetensors", weights, dtype=torch.bfloat16),
        "fp8": writers.write_quantized(root / "tiny-krea2-turbo-fp8.safetensors", {f"model.diffusion_model.{k}": v for k, v in weights.items()},
                                       "fp8_scaled", layers=[f"model.diffusion_model.{k}" for k in linears], style="metadata"),
        "diffusers": writers.write_safetensors(root / "tiny-krea2-turbo-diffusers.safetensors", diffusers_names(weights), dtype=torch.bfloat16),
    }
    enc = tiny_text_encoder(seed)
    te = {f"model.language_model.{k}": v.detach().clone() for k, v in enc.state_dict().items()}
    te["model.visual.patch_embed.proj.weight"] = torch.zeros(8, 3, 2, 16, 16, dtype=torch.bfloat16)
    files["text"] = writers.write_safetensors(root / "tiny-qwen3vl-36l.safetensors", te)
    files["text_vl"] = write_vl(tiny_vl_encoder(seed), root / "tiny-qwen3vl-36l-vision.safetensors")
    torch.manual_seed(seed + 2)
    vae = wan.WanVAE(wan.WanVaeConfig(16, 8, 8, (1, 2, 4, 4), 1, (False, True, True), 3, 3, 3, False, True))
    files["vae"] = writers.write_safetensors(root / "tiny-qwen-image-vae.safetensors", {k: v.detach().contiguous() for k, v in vae.state_dict().items()})
    gen = torch.Generator().manual_seed(seed + 1)
    targets = {"blocks.0.attn.wq": (256, 256), "blocks.1.mlp.gate": (512, 256), "txtfusion.refiner_blocks.0.attn.wk": (32, 64),
               "first": (256, 64), "tproj.1": (1536, 256)}
    lora, aitk = {}, {}
    for module, (out_dim, in_dim) in targets.items():
        down, up = torch.randn(4, in_dim, generator=gen) * 0.3, torch.randn(out_dim, 4, generator=gen) * 0.3
        lora[f"diffusion_model.{module}.lora_down.weight"], lora[f"diffusion_model.{module}.lora_up.weight"] = down, up
        lora[f"diffusion_model.{module}.alpha"] = torch.tensor(4.0)
        aitk[f"base_model.model.{module}.lora_A.weight"], aitk[f"base_model.model.{module}.lora_B.weight"] = down * 0.5, up
    lora["diffusion_model.first.diff_b"] = torch.randn(256, generator=gen) * 0.1
    lora["diffusion_model.tproj.1.diff_b"] = torch.randn(1536, generator=gen) * 0.1
    files["lora"] = writers.write_safetensors(root / "tiny-krea2-lora.safetensors", lora, dtype=torch.bfloat16)
    files["lora_aitk"] = writers.write_safetensors(root / "tiny-krea2-lora-aitk.safetensors", aitk, dtype=torch.bfloat16)
    # graft validate needs an installed Qwen3-VL-4B encoder (the header rules know the real sizes only): a sparse file from a
    # captured header, when one is there (`$GRAFT_SCRATCH_DIR/headers/qwen3vl_4b/*.header.json`).
    captured = sorted((Path(os.environ.get("GRAFT_SCRATCH_DIR", "")) / "headers" / "qwen3vl_4b").glob("*.header.json"))
    if captured:
        from graft_core_dev.tiny.sparse import sparse_file

        files["text_header"] = sparse_file(captured[0], root / "qwen3vl-4b-sparse.safetensors")
    return files


def _file(path: Path, kind: str, arch: str = NAME) -> dict:
    return {"path": str(path), "name": path.name, "kind": kind, "arch": arch}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model", variant: str = "turbo") -> list[dict]:
        return [{"id": "load", "node": "LoadKrea2Model", "inputs": {"file": _file(files[role], "diffusion_model"), "variant": variant,
                                                               "weight_dtype": "auto", "memory_mode": "auto"}},
                {"id": "te", "node": "LoadTextEncoder", "inputs": {"file": _file(files["text"], "text_encoder", "-"), "family": NAME,
                                                                   "weight_dtype": "auto", "device": "cpu", "vision": "off"}},
                {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae", "qwen_image"), "family": NAME, "dtype": "fp32"}},
                {"id": "cond", "node": "TextEncodeKrea2", "inputs": {"clip": {"$from": "te.clip"}, "text": "a red fox in snow"}},
                {"id": "neg", "node": "TextEncodeKrea2", "inputs": {"clip": {"$from": "te.clip"}, "text": ""}},
                {"id": "empty", "node": "EmptyLatent", "inputs": {"arch": NAME, "preset": "custom", "width": SIZE, "height": SIZE, "batch": 1}}]

    def sample(sid: str, model: str, latent: str, *, steps: int = 3, cfg: float = 1.0, denoise: float = 1.0, seed: int = 7) -> dict:
        return {"id": sid, "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": "cond.conditioning"},
                                                        "negative": {"$from": "neg.conditioning"}, "latent": {"$from": latent}, "seed": seed,
                                                        "steps": steps, "cfg": cfg, "sampler": "euler", "scheduler": "simple",
                                                        "denoise": denoise}}

    def decode(did: str, latent: str) -> dict:
        return {"id": did, "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": latent}, "tiled": False,
                                                          "tile_size": 512, "overlap": 64}}

    def lora(strength: float, role: str = "lora") -> dict:
        return {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files[role], "lora"),
                                                             "strength_model": strength, "strength_clip": 0.0}}

    plain = [sample("sample", "load.model", "empty.latent"), decode("decode", "sample.latent")]
    second = [{"id": "enc", "node": "VAEEncode", "inputs": {"vae": {"$from": "vae.vae"}, "image": {"$from": "decode.image"}, "tiled": False,
                                                            "tile_size": 512}},
              sample("sample2", "load.model", "enc.latent", denoise=0.6, seed=8), decode("decode2", "sample2.latent")]
    hires = [{"id": "up", "node": "LatentUpscale", "inputs": {"latent": {"$from": "sample.latent"}, "method": "bicubic", "mode": "by_factor",
                                                              "factor": 1.5}},
             sample("sample2", "load.model", "up.latent", denoise=0.5, seed=8), decode("decode2", "sample2.latent")]
    with_lora = [sample("sample", "lora.model", "empty.latent"), decode("decode", "sample.latent")]

    # reference editing: the turbo picture (decode.image) is the source; a 2:1 copy is the subject (the fit protocol's
    # aspect-mismatch branch: a 64 x 32 reference centred in the 64 x 64 output)
    def edit_chain(*, refs: int = 1, grounded: int = 1, boost: float = 1.0, position: str = "aligned", cfg: float = 1.0,
                   neg_ref: bool = False, text_only: bool = False) -> list[dict]:
        pics = ["decode.image", "big.image"][:max(refs, grounded)]
        nodes = [{"id": "tev", "node": "LoadTextEncoder", "inputs": {"file": _file(files["text_vl"], "text_encoder", "-"), "family": NAME,
                                                                     "weight_dtype": "auto", "device": "cpu", "vision": "auto"}},
                 {"id": "big", "node": "ImageScale", "inputs": {"image": {"$from": "decode.image"}, "mode": "to_size", "width": 96, "height": 48,
                                                                "factor": 1.0, "method": "bicubic", "crop": "none"}}]

        def grounded_cond(gid: str, text: str) -> dict:
            ins = {"clip": {"$from": "tev.clip"}, "text": text, "image": {"$from": pics[0]}, "grounding_px": 48}
            if grounded > 1:
                ins["image_2"] = {"$from": pics[1]}
            return {"id": gid, "node": "TextEncodeKrea2Edit", "inputs": ins}

        def reference(rid: str, cond: str, pic: str, pos: str = "aligned", bst: float = 1.0) -> dict:
            return {"id": rid, "node": "Krea2EditReference", "inputs": {"conditioning": {"$from": cond}, "vae": {"$from": "vae.vae"},
                                                                        "image": {"$from": pic}, "target": {"$from": "empty.latent"},
                                                                        "fit": "fit", "position": pos, "boost": bst}}

        if text_only:
            nodes.append({"id": "gpos", "node": "TextEncodeKrea2", "inputs": {"clip": {"$from": "tev.clip"}, "text": "make the fox blue"}})
        else:
            nodes.append(grounded_cond("gpos", "make the fox blue"))
        last = "gpos.conditioning"
        for k in range(refs):
            nodes.append(reference(f"ref{k}", last, pics[k], position if k == refs - 1 else "aligned", boost if k == refs - 1 else 1.0))
            last = f"ref{k}.conditioning"
        nodes.append(grounded_cond("gneg", ""))
        neg = "gneg.conditioning"
        if neg_ref:
            nodes.append(reference("nref0", neg, pics[0]))
            neg = "nref0.conditioning"
        nodes.append({"id": "sample3", "node": "Sampler", "inputs": {"model": {"$from": "load.model"}, "positive": {"$from": last},
                                                                    "negative": {"$from": neg}, "latent": {"$from": "empty.latent"}, "seed": 9,
                                                                    "steps": 3, "cfg": cfg, "sampler": "euler", "scheduler": "simple",
                                                                    "denoise": 1.0}})
        return [*nodes, decode("decode3", "sample3.latent")]
    return {
        "turbo": [*load(), *plain],
        "raw_cfg": [*load(variant="raw"), sample("sample", "load.model", "empty.latent", cfg=4.5), decode("decode", "sample.latent")],
        "lora0": [*load(), lora(0.0), *with_lora],
        "lora1": [*load(), lora(1.0), *with_lora],
        "lora_aitk": [*load(), lora(1.0, "lora_aitk"), *with_lora],
        "fp8": [*load("fp8"), *plain],
        "fp8_lora1": [*load("fp8"), lora(1.0), *with_lora],  # the fp8 block linears take the LoRA on the side path
        "diffusers": [*load("diffusers"), *plain],
        "img2img": [*load(), *plain, *second],
        "hires": [*load(), *plain, *hires],
        "edit": [*load(), *plain, *edit_chain()],
        "edit_text_only": [*load(), *plain, *edit_chain(text_only=True)],
        "edit_two": [*load(), *plain, *edit_chain(refs=2, grounded=2)],
        "edit_boost": [*load(), *plain, *edit_chain(boost=3.0)],
        "edit_beside": [*load(), *plain, *edit_chain(position="beside")],
        "edit_cfg": [*load(variant="raw"), *plain, *edit_chain(cfg=3.0)],
        "edit_cfg_negref": [*load(variant="raw"), *plain, *edit_chain(cfg=3.0, neg_ref=True)],
    }


def dry(header: dict):
    """The network on meta, sized from the header, against the loader's key conversion."""
    from graft_core_dev.tiny.dry import dry_load

    from graft_core.families.krea2.inspect import detect, names_of

    info = detect(header)

    def build(shapes):
        from graft_core.families.krea2.network import Krea2Transformer

        return Krea2Transformer(info.config)

    def convert(shapes):
        named = names_of({k: _Shaped(s) for k, s in shapes.items()}, info.prefix, info.layout)
        return {k: tuple(v.shape) for k, v in named.items()}

    return dry_load(header, build, convert)


class _Shaped:
    def __init__(self, shape):
        self.shape = tuple(shape)


# -- offline oracles -------------------------------------------------------------------------------------------------


def _rel(a, b) -> float:
    return float((a.float() - b.float()).abs().max() / b.float().abs().max().clamp_min(1e-12))


def transformer_oracle(seed: int = 0) -> list[str]:
    """The network against diffusers' Krea2Transformer2DModel with the same tiny weights: fp32 and bf16 (norm scales kept
    in fp32 as diffusers' from_pretrained keeps them), with a padded-and-masked text batch, and the pads-removed form
    the text recipe hands over against the fixed-length masked one."""
    import torch
    from diffusers.models.transformers.transformer_krea2 import Krea2Transformer2DModel

    from graft_core.families.krea2.loaders import convert
    from graft_core.families.krea2.inspect import FileInfo

    problems, lines = [], []
    weights = tiny_weights(seed)
    t = _TINY
    ref = Krea2Transformer2DModel(in_channels=t["in_channels"], num_layers=t["layers"], attention_head_dim=t["head_dim"],
                                  num_attention_heads=t["inner"] // t["head_dim"], num_key_value_heads=t["kv_heads"],
                                  intermediate_size=t["mlp_hidden"], timestep_embed_dim=t["time_dim"], text_hidden_dim=t["text_dim"],
                                  num_text_layers=t["text_layers"], text_num_attention_heads=t["text_dim"] // t["text_head_dim"],
                                  text_num_key_value_heads=t["text_kv_heads"], text_intermediate_size=t["text_mlp_hidden"],
                                  num_layerwise_text_blocks=t["layerwise_blocks"], num_refiner_text_blocks=t["refiner_blocks"]).eval()
    missing, unexpected = ref.load_state_dict(diffusers_names(weights), strict=False)
    if missing or unexpected:
        problems.append(f"diffusers names: missing {missing[:3]}, unexpected {unexpected[:3]}")
    # our loader's conversion of the diffusers names back to the original ones
    info = FileInfo("", "diffusers", "bf16", None, tiny_config(), False)
    net = tiny_network().eval()
    back = convert(diffusers_names(weights), info)
    res = net.load_state_dict(back, strict=True)
    gen = torch.Generator().manual_seed(seed + 5)
    b, h, w, length = 2, 4, 6, 9
    x = torch.randn(b, h * w, 64, generator=gen)
    ctx = torch.randn(b, length, 12, t["text_dim"], generator=gen)
    mask = torch.ones(b, length, dtype=torch.bool)
    mask[1, 6:] = False
    ts = torch.tensor([0.9, 0.35])
    ids = Krea2Pipeline_position_ids(length, h, w)
    for dtype in (torch.float32, torch.bfloat16):
        r = ref.to(dtype)
        if dtype == torch.bfloat16:
            for name, mod in r.named_modules():
                if type(mod).__name__ == "Krea2RMSNorm":
                    mod.weight.data = mod.weight.data.float()
        n = net.to(dtype)
        with torch.inference_mode():
            want = r(x.to(dtype), ctx.to(dtype), ts.to(dtype), ids, encoder_attention_mask=mask, return_dict=False)[0]
            got = n(x.to(dtype), ctx.to(dtype), ts.to(dtype), (h, w), context_mask=mask)
            trimmed = n(x[1:].to(dtype), ctx[1:, :6].to(dtype), ts[1:].to(dtype), (h, w))
        rel, rel_trim = _rel(got, want), _rel(trimmed, got[1:])
        lines.append(f"transformer {str(dtype)[6:]}: max |graft - diffusers| / max |diffusers| = {rel:.2e}; pads removed vs masked {rel_trim:.2e}")
        limit = 1e-6 if dtype == torch.float32 else 0.0
        if rel > limit:
            problems.append(f"transformer {dtype}: relative difference {rel:.2e} above {limit}")
        if rel_trim > (1e-5 if dtype == torch.float32 else 2e-2):
            problems.append(f"transformer {dtype}: pads removed differs from masked by {rel_trim:.2e}")
    lines.append(f"loaded diffusers-layout weights into the network: {res}")
    return lines + [f"PROBLEM {p}" for p in problems]


def Krea2Pipeline_position_ids(length: int, h: int, w: int):
    from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline

    return Krea2Pipeline.prepare_position_ids(length, h, w, "cpu")


def text_oracle(seed: int = 0) -> list[str]:
    """The recipe against Krea2Pipeline.get_text_hidden_states on a tiny 36-layer Qwen3-VL (the vendored tokenizer, the
    same weights read back through the runtime's loader): the valid rows of every tap, the mask, the truncation of a long
    prompt, and a two-prompt batch against one prompt at a time."""
    import tempfile
    from types import SimpleNamespace

    import torch
    from diffusers.pipelines.krea2.pipeline_krea2 import Krea2Pipeline

    from graft_core.families.krea2 import text as T
    from graft_core.text.load import build
    from graft_core.text.registry import inspect
    from graft_core.text.run import encode
    from graft_core.text.tokenize import tokenizer
    from graft_core_dev.tiny import writers

    problems, lines = [], []
    ref = tiny_text_encoder(seed)
    with tempfile.TemporaryDirectory() as tmp:
        state = {f"model.language_model.{k}": v.detach().clone() for k, v in ref.state_dict().items()}
        state["model.visual.patch_embed.proj.weight"] = torch.zeros(8, 3, 2, 16, 16, dtype=torch.bfloat16)
        path = writers.write_safetensors(Path(tmp) / "te.safetensors", state)
        info = inspect(path, prefer="qwen3_vl")
        module = build(info, path, layers=35, device="cpu")
    tok = tokenizer("qwen3_vl")

    class _Encoder:
        def __call__(self, **kw):
            return ref(**kw)

    fake = SimpleNamespace(tokenizer=tok, text_encoder=_Encoder(), _execution_device="cpu", text_encoder_select_layers=tuple(range(2, 36, 3)),
                           prompt_template_encode_prefix=T.PREFIX, prompt_template_encode_suffix=T.SUFFIX,
                           prompt_template_encode_start_idx=34, prompt_template_encode_num_suffix_tokens=5)
    long = " ".join(f"word{i} and a fox" for i in range(200))
    prompts = ["a red fox in snow", "", long]
    with torch.inference_mode():
        for prompt in prompts:
            states, mask = Krea2Pipeline.get_text_hidden_states(fake, prompt, 512, "cpu")
            want = states[0][mask[0]]  # [L_valid, K, D]
            out = encode(module, T.RECIPE, [prompt])
            got = out.embeds[0].permute(1, 0, 2)
            same = got.shape == want.shape and bool(torch.equal(got, want))
            diff = float((got.float() - want.float()).abs().max()) if got.shape == want.shape else float("nan")
            lines.append(f"text {len(prompt)} chars: {tuple(got.shape)} valid tokens of {tuple(states.shape)}, bit-identical {same} (max diff {diff:.3g})")
            if not same and not diff <= 0.02:
                problems.append(f"text recipe differs for a {len(prompt)}-char prompt: shapes {tuple(got.shape)} / {tuple(want.shape)}, diff {diff}")
        both = encode(module, T.RECIPE, prompts[:2])
        alone = [encode(module, T.RECIPE, [p]).embeds[0] for p in prompts[:2]]
        batch_same = all(torch.equal(a, c) for a, c in zip(both.embeds, alone))
        lines.append(f"text batch of 2 == one at a time: {batch_same}")
        if not batch_same:
            problems.append("text: a batch of two prompts differs from one at a time")
    return lines + [f"PROBLEM {p}" for p in problems]


def lora_mapping(model_path: str, lora_path: str) -> list[str]:
    """Map a real LoRA file onto the network built from a real transformer header (no tensor data of the model read)."""
    import torch
    from safetensors import safe_open

    from graft_core.families.krea2.lora_keys import model_index
    from graft_core.loras.mapping import plan_file
    from graft_core.loras.targets import TargetIndex

    with safe_open(str(lora_path), framework="pt", device="cpu") as handle:
        metadata = dict(handle.metadata() or {})
        tensors = {k: torch.empty(handle.get_slice(k).get_shape(), device="meta") for k in handle.keys()}
    _planned, report = plan_file(tensors, metadata, TargetIndex("krea2", {"model": model_index(Path(model_path))}), ["model"])
    return [f"LoRA mapping of {Path(lora_path).name} onto {Path(model_path).name}: {report.summary()}", *report.problems()]


def oracle(seed: int = 0) -> int:
    lines = transformer_oracle(seed) + text_oracle(seed)
    print("\n".join(lines))
    bad = [line for line in lines if line.startswith("PROBLEM")]
    print("krea2 oracle:", "OK" if not bad else f"{len(bad)} problems")
    return 1 if bad else 0
