"""Harness file of Unlimited-SVG (families/unlimited_svg) for `python -m graft_core_dev.check_family unlimited_svg`.

A tiny folder in the release's layout: one bf16 safetensors file with the release's names (the experts unstacked, as the release
stores them) and its index, a config.json of the release's shape with small sizes, and a tokenizer.json of the release's special
tokens, "<image>", " SVG:" and a few SVG pieces. The network is random but steered so that greedy decoding writes a small SVG after
the prompt (each piece's lm_head row is the embedding of the piece before it). The chains load it and redraw a picture, with and
without its alpha, greedily and sampled.
"""

from __future__ import annotations

import json
from pathlib import Path

NAME = "unlimited_svg"
PLUGIN = "python/plugins/graft-core-nodes"
# The template opens examples/input/diagram.png, which `graft validate` looks for beside the template, so it is validated where the
# app opens it (with the examples' folder), not here; test_unlimited_svg.Template checks its wiring.
EXAMPLES: list[str] = []
WITH = ("python/plugins/graft-media",)
MODEL_FOLDER = "captioner"
NO_REGIONAL = True  # no prompt
FOLDER = "unlimited-svg-tiny"
SPECIALS = ["<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<｜▁pad▁｜>", "<image>"]
PIECES = [" SVG:", '<svg viewBox="0 0 8 8" width="8" height="8">', '<rect width="8" height="8" fill="#e33"/>',
          '<circle cx="4" cy="4" r="2" fill="#36c"/>', "</svg>"]
VOCAB = 64
SPARSE = {"model": {"kind": "captioner", "arch": "unlimited_svg"}}


def encoder_config():
    from graft_core.families.unlimited_svg.encoder import EncoderConfig

    return EncoderConfig(sam_width=32, sam_depth=2, sam_heads=2, sam_patch=16, sam_grid=8, sam_mlp=64, window=4, global_blocks=(1,), neck=16,
                         down=(24, 32), clip_width=32, clip_depth=2, clip_heads=2, clip_mlp=64, clip_patch=14, clip_grid=2, embed=48)


def decoder_config():
    from graft_core.families.unlimited_svg.decoder import DecoderConfig

    return DecoderConfig(vocab=VOCAB, hidden=48, layers=3, heads=4, kv_heads=4, head_dim=12, dense=40, moe=16, experts=8, top_k=6, shared=2,
                         first_dense=1)


def config_json() -> dict:
    """config.json of the release with the tiny sizes."""
    enc, dec = encoder_config(), decoder_config()
    language = {"bos_token_id": 0, "eos_token_id": 1, "first_k_dense_replace": dec.first_dense, "hidden_size": dec.hidden,
                "intermediate_size": dec.dense, "kv_lora_rank": None, "lm_head": True, "max_position_embeddings": 32768,
                "moe_intermediate_size": dec.moe, "n_group": 1, "n_routed_experts": dec.experts, "n_shared_experts": dec.shared,
                "num_attention_heads": dec.heads, "num_experts_per_tok": dec.top_k, "num_hidden_layers": dec.layers,
                "num_key_value_heads": dec.kv_heads, "q_lora_rank": None, "qk_nope_head_dim": 0, "qk_rope_head_dim": 0, "rm_head": False,
                "topk_group": 1, "topk_method": "greedy", "use_mla": False, "v_head_dim": 0, "vocab_size": dec.vocab}
    return {"architectures": ["UnlimitedSVGForCausalLM", "DeepseekOCRForCausalLM"], "model_type": "deepseek_vl_v2", "language_config": language,
            "projector_config": {"input_dim": enc.clip_width + enc.down[1], "model_type": "mlp_projector", "n_embed": enc.embed,
                                 "projector_type": "linear"},
            "vision_config": {"image_size": 1024, "model_name": "deeplip_b_l", "model_type": "vision",
                              "width": {"clip-l-14-224": {"heads": enc.clip_heads, "image_size": 224, "layers": enc.clip_depth,
                                                          "patch_size": enc.clip_patch, "width": enc.clip_width},
                                        "sam_vit_b": {"downsample_channels": list(enc.down), "global_attn_indexes": list(enc.global_blocks),
                                                      "heads": enc.sam_heads, "layers": enc.sam_depth, "width": enc.sam_width}}},
            **language}


def write_tokenizer(folder: Path) -> Path:
    """tokenizer.json: the special tokens, the prompt's pieces and the SVG pieces as whole tokens, filler words after them."""
    from tokenizers import AddedToken, Tokenizer, decoders, models

    names = [*SPECIALS, *PIECES]
    vocab = {s: i for i, s in enumerate(names)}
    vocab.update({f"w{i}": i for i in range(len(names), VOCAB - 1)})
    vocab["[UNK]"] = VOCAB - 1
    tok = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens([AddedToken(s, normalized=False) for s in SPECIALS])
    tok.add_tokens([AddedToken(s, normalized=False) for s in PIECES])
    folder.mkdir(parents=True, exist_ok=True)
    tok.save(str(folder / "tokenizer.json"))
    return folder / "tokenizer.json"


def release_state(net, seed: int, steer: bool) -> dict:
    """The network's tensors under the release's names (experts unstacked), random; `steer`: greedy decoding writes PIECES after the
    prompt, then the end token."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    out = {}
    for key, value in net.state_dict().items():
        if key.endswith("norm.weight") or key.endswith("layernorm.weight") or ".norm1." in key or ".norm2." in key or "layer_norm" in key or "pre_layrnorm.weight" in key or key.endswith(".neck.1.weight") or key.endswith(".neck.3.weight"):
            v = 1 + 0.05 * torch.randn(value.shape, generator=gen)
        elif key == "model.embed_tokens.weight":
            v = torch.randn(value.shape, generator=gen)
        else:
            v = torch.randn(value.shape, generator=gen) * (0.02 if steer else 0.3 / max(1, value.shape[-1]) ** 0.5 * 2)
        out[key] = v
    if steer:
        embed = out["model.embed_tokens.weight"]
        head = out["lm_head.weight"] * 0
        chain = [4 + i for i in range(len(PIECES))] + [1]  # " SVG:" -> the pieces -> the end token
        for before, after in zip(chain, chain[1:]):
            head[after] = embed[before] * 4
        out["lm_head.weight"] = head
    flat = {}
    for key, value in out.items():
        if ".mlp.experts." in key:
            base, proj = key.split(".mlp.experts.")
            for n in range(value.shape[0]):
                flat[f"{base}.mlp.experts.{n}.{proj}.weight"] = value[n]
        else:
            flat[key] = value
    return flat


def write_folder(folder: Path, seed: int = 0, steer: bool = True) -> Path:
    import torch

    from graft_core.families.unlimited_svg.decoder import UnlimitedSVG
    from graft_core_dev.tiny import writers

    folder.mkdir(parents=True, exist_ok=True)
    net = UnlimitedSVG(encoder_config(), decoder_config())
    state = release_state(net, seed, steer)
    name = "model-00001-of-000001.safetensors"
    writers.write_safetensors(folder / name, state, dtype=torch.bfloat16)
    (folder / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": {k: name for k in state}}), encoding="utf-8")
    (folder / "config.json").write_text(json.dumps(config_json(), indent=2), encoding="utf-8")
    (folder / "processor_config.json").write_text(json.dumps({"image_mean": [0.5] * 3, "image_std": [0.5] * 3, "image_token": "<image>",
                                                              "downsample_ratio": 4, "patch_size": 16}), encoding="utf-8")
    write_tokenizer(folder)
    return folder


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    return {"model": write_folder(root / FOLDER, seed)}


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    image = str(Path(__file__).resolve().parents[6] / "examples/input/source.png")
    folder = files["model"]

    def redraw(**inputs) -> list[dict]:
        return [{"id": "load", "node": "LoadUnlimitedSVG", "inputs": {"model": {"path": str(folder), "name": folder.name, "kind": "captioner",
                                                                                  "arch": "unlimited_svg", "folder": True}}},
                {"id": "img", "node": "LoadImage", "inputs": {"file": {"path": image}}},
                {"id": "svg", "node": "UnlimitedSVGImageToSVG", "inputs": {"model": {"$from": "load.model"}, "image": {"$from": "img.image"},
                                                                          "max_new_tokens": 64, **inputs}}]

    return {"redraw": redraw(), "alpha": redraw(mask={"$from": "img.mask"}), "sampled": redraw(temperature=0.5, seed=3)}
