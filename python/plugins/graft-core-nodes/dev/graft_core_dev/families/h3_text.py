"""MiniMax H3 text conditioning checks (HX2): the recipe against diffusers, the encoder file, and the GPU fingerprint.

    python -m graft_core_dev.families.h3_text tiny [--tokenizer DIR]   # CPU: tiny Qwen3-VL vs diffusers' H3 text step
    python -m graft_core_dev.families.h3_text file ENCODER             # CPU: detect + dry load + AWQ scale direction (layer 0)
    python -m graft_core_dev.families.h3_text real ENCODER --device cuda --out DIR   # batch entry (L): the real encoder

`tiny` builds a 6-layer Qwen3-VL (random weights, bf16) and runs diffusers' get_qwen3vl_prompt_embeds (the function
MiniMaxH3TextEncoderStep calls) on it at layer 5, then the Graft path on the same weights written the way the published
export is (the first 5 layers, no final norm, model.* + visual.*): detection, the truncated build, the H3 recipe
(retargeted to layer 5) and TextEncodeMiniMaxH3 through the worker's node host. Token ids are compared with the release's
own tokenizer when its folder is given (--tokenizer, tokenizer.json + tokenizer_config.json of MiniMaxAI/MiniMax-H3).

real loads the 50-layer encoder through the Graft loader on the given device, encodes the fixed prompts with the H3
recipe and compares each with a plain transformers forward of the same module (hidden_states[50]), then writes
fingerprint.json (token count, mean, std, mean row norm, first values, cosine between prompts, peak memory, times).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import tempfile
import time
from pathlib import Path

import torch

_TOKYO = "".join(map(chr, (0x6771, 0x4EAC, 0x306E, 0x591C)))
PROMPTS = {
    "video": "A red fox trots across a snowy field at dawn, its breath steaming; soft wind, crunching snow and a distant crow.",
    "short": "a cat",
    "mixed": f"Rain on a Tokyo street at night, {_TOKYO}, neon signs, footsteps and thunder.  Two spaces, <d> tag.",
}
problems: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        problems.append(what)


def tiny_model(layers: int = 6, seed: int = 0):
    import transformers

    from graft_core.configs import load_config

    raw = load_config("qwen3-vl")
    text = dict(raw["text_config"])
    text.update(hidden_size=64, intermediate_size=128, num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                vocab_size=151936, use_cache=False)
    text["rope_scaling"] = {**text.get("rope_scaling", {}), "mrope_section": [4, 2, 2]}
    for key in ("architectures", "torch_dtype", "dtype", "transformers_version", "model_type"):
        text.pop(key, None)
    vision = {"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 2, "out_hidden_size": 64, "patch_size": 16,
              "spatial_merge_size": 2, "temporal_patch_size": 2, "num_position_embeddings": 64, "deepstack_visual_indexes": [0]}
    cfg = transformers.Qwen3VLConfig(text_config=text, vision_config=vision, image_token_id=151655, video_token_id=151656,
                                     vision_start_token_id=151652, vision_end_token_id=151653)
    cfg._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    model = transformers.Qwen3VLForConditionalGeneration(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.normal_(1.0, 0.1)
            else:
                p.normal_(0.0, 0.08)
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16)
    return model.eval()


def export_like(model, path: Path, layers: int) -> Path:
    """The published export's layout: model.embed_tokens, model.layers.0..layers-1, no model.norm, visual.*, no lm_head."""
    from graft_core_dev.tiny.writers import write_safetensors

    state = {}
    for k, v in model.model.language_model.state_dict().items():
        if k.startswith("norm.") or (k.startswith("layers.") and int(k.split(".")[1]) >= layers):
            continue
        state[f"model.{k}"] = v.detach().clone()
    for k, v in model.model.visual.state_dict().items():
        state[f"visual.{k}"] = v.detach().clone()
    return write_safetensors(path, state)


class _Processor:
    """What get_qwen3vl_prompt_embeds needs of the processor: the token type ids (text-only: 0 except vision pads)."""

    def __init__(self, image_id: int, video_id: int):
        self.image_id, self.video_id = image_id, video_id

    def create_mm_token_type_ids(self, batch):
        return [[1 if t == self.image_id else 2 if t == self.video_id else 0 for t in ids] for ids in batch]


def processor_for(tok):
    """The release's processor class when it builds offline, else the same token-type rule."""
    try:
        from transformers import Qwen3VLProcessor
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor
        from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

        proc = Qwen3VLProcessor(image_processor=Qwen2VLImageProcessor(), tokenizer=tok, video_processor=Qwen3VLVideoProcessor())
        proc.create_mm_token_type_ids([[1, 2]])
        return proc, "Qwen3VLProcessor"
    except Exception as err:  # noqa: BLE001
        return _Processor(151655, 151656), f"token-type shim ({type(err).__name__})"


def tiny(args) -> None:
    from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds

    from graft_core.families.h3.text import LAYER, RECIPE, SLOT
    from graft_core.text.load import build
    from graft_core.text.registry import get_recipe, inspect, needed_layers
    from graft_core.text.run import encode, plain_text
    from graft_core.text.spec import TapSpec
    from graft_core.text.tokenize import tokenizer
    from graft_core_dev.tiny.writers import write_safetensors

    check(get_recipe(RECIPE.id) is RECIPE and RECIPE.taps.layers == (LAYER,) and RECIPE.padding == "none" and SLOT.options["recipe"] == RECIPE.id,
          f"recipe {RECIPE.id} registered: hidden_states[{LAYER}], pre-norm, no padding, slot {SLOT.subtype}")
    check(needed_layers(RECIPE, 50) == 50 and needed_layers(RECIPE, 64) == 50, "the recipe builds 50 layers of the 50-layer export and of a full 64-layer file")
    tok = tokenizer("qwen3_vl")
    ref_tok = None
    if args.tokenizer:
        from transformers import AutoTokenizer

        ref_tok = AutoTokenizer.from_pretrained(str(args.tokenizer), local_files_only=True)
    for name, prompt in PROMPTS.items():
        rendered = RECIPE.render(plain_text(prompt)).text
        ids = tok(rendered, add_special_tokens=False)["input_ids"]
        if name != "mixed":
            check(rendered == prompt, f"{name}: the prompt goes in verbatim (no template)")
        else:
            check(rendered == " ".join(prompt.split()), f"{name}: runs of whitespace collapse to one space (T1's plain_text), else verbatim")
        if ref_tok is not None:
            want = ref_tok(rendered, add_special_tokens=False)["input_ids"]
            if name == "mixed":
                check(ids != want, f"{name}: a prompt with a release-only tag (<d>) tokenizes differently (expected, warned)")
            else:
                check(ids == want, f"{name}: vendored qwen3_vl ids == the release tokenizer's ({len(ids)} tokens)")
    if ref_tok is not None:
        extra = ["<d>", "</d>", "<|cutoff|>", "<|lyrics_start|>", "<|caption_end|>"]
        a = [tok(x, add_special_tokens=False)["input_ids"] for x in extra]
        b = [ref_tok(x, add_special_tokens=False)["input_ids"] for x in extra]
        same = [x for x, i, j in zip(extra, a, b) if i == j]
        print(f"info the release config's extra special tokens map to added ids {dict(zip(extra, b))}; the vendored tokenizer "
              f"splits them ({dict(zip(extra, a))}); same for {same} (known difference, warned by the encode node)")
        from graft_core.families.h3.text import RELEASE_ONLY_TOKENS

        check(set(extra) <= set(RELEASE_ONLY_TOKENS), "the encode node knows the release-only special tokens")

    model = tiny_model(6)
    k = 5  # tiny stand-in for layer 50 of 64: a 6-layer model read at hidden_states[5]
    small = dataclasses.replace(RECIPE, id="minimax_h3.tiny", taps=TapSpec(layers=(k,), prenorm_last=True))
    proc, how = processor_for(tok)
    with tempfile.TemporaryDirectory(prefix="graft-h3-text-") as tmp:
        path = export_like(model, Path(tmp) / "h3-te-tiny.safetensors", k)
        info = inspect(path)
        check(info.family == "qwen3_vl" and info.layers == k and not info.has_norm, f"export layout detected: {info.family} {info.layout}, "
              f"{info.layers} layers, final norm {info.has_norm}, vision {info.vision}")
        enc = build(info, path, layers=needed_layers(small, info.layers))
        check(enc.built == k, f"built {enc.built} of {info.layers} layers")
        full_path = write_safetensors(Path(tmp) / "full.safetensors",
                                      {**{f"model.language_model.{n}": v for n, v in model.model.language_model.state_dict().items()},
                                       **{f"model.visual.{n}": v for n, v in model.model.visual.state_dict().items()}})
        full_info = inspect(full_path)
        full = build(full_info, full_path, layers=needed_layers(small, full_info.layers))
        check(full.built == k and full_info.layers == 6 and full_info.has_norm, f"full 6-layer file built to {full.built} layers for the tap")
        for name, prompt in PROMPTS.items():
            ids = tok(small.render(plain_text(prompt)).text, add_special_tokens=False)["input_ids"]
            with torch.inference_mode():
                want = get_qwen3vl_prompt_embeds(model, proc, ids, {}, text_encoder_layer=k, device=torch.device("cpu"), dtype=torch.bfloat16)[0]
            got = encode(enc, small, [prompt]).embeds[0]
            got_full = encode(full, small, [prompt]).embeds[0]
            diff = (got.float() - want.float()).abs().max().item()
            check(got.shape == want.shape and diff == 0.0, f"{name}: Graft (export layout) == diffusers get_qwen3vl_prompt_embeds "
                  f"hidden_states[{k}] ({tuple(got.shape)}, max diff {diff:.3g}, processor {how})")
            check(torch.equal(got_full, got), f"{name}: full file truncated to the tap == the export without a norm")
        _node(Path(tmp), model, k)


def _node(root: Path, model, k: int) -> None:
    """LoadTextEncoder (family h3) -> TextEncodeMiniMaxH3 through the worker's node host, on the tiny export."""
    from graft.manifest import build as build_manifest

    import graft_core.families.h3.text as h3_text
    from graft_core.text.registry import _recipes
    from graft_core.text.spec import TapSpec
    from graft_core_dev.tiny.chain import host_for, run

    # The tiny file has 5 layers: point the recipe the slot names at layer 5 for this run (same render, padding, post).
    original = h3_text.RECIPE
    tiny_recipe = dataclasses.replace(original, taps=TapSpec(layers=(k,), prenorm_last=True))
    _recipes[original.id] = tiny_recipe
    h3_text.RECIPE = tiny_recipe
    try:
        path = export_like(model, root / "h3-te-node.safetensors", k)
        plugin = Path(__file__).resolve().parents[3]
        mirror = root / "plugin"
        mirror.mkdir()
        for name in ("src", "pyproject.toml"):
            (mirror / name).symlink_to(plugin / name)
        build_manifest(mirror)
        host = host_for(mirror)
        out = run(host, [{"id": "te", "node": "LoadTextEncoder",
                          "inputs": {"file": {"path": str(path), "name": path.name, "kind": "text_encoder"}, "family": "h3",
                                     "residency": "unload_after_use"}},
                         {"id": "enc", "node": "TextEncodeMiniMaxH3", "inputs": {"clip": {"$from": "te.clip"}, "text": PROMPTS["video"]}},
                         {"id": "img", "node": "TextEncodeMiniMaxH3Image", "inputs": {"clip": {"$from": "te.clip"}, "text": "x"}}][:2])
        clip = out.outputs["te.clip"].value
        desc = clip.descriptor
        check(clip.arch == "h3" and desc["layers"] == k and desc["slot"] == "qwen" and desc.get("residency") == "unload_after_use",
              f"LoadTextEncoder family h3: Clip<{clip.arch}>, {desc.get('layers')} layers, slot {desc.get('slot')}, residency {desc.get('residency')}")
        cond = out.outputs["enc.conditioning"].value
        entry = cond.entries[0]
        tok_ids = len(entry.cross_attn[0])
        check(cond.arch == "h3" and entry.cross_attn.dtype == torch.bfloat16 and entry.cross_attn.shape[-1] == 64
              and entry.extras.get("text_tag") == 1 and entry.extras.get("tokens") == tok_ids,
              f"TextEncodeMiniMaxH3: Conditioning<{cond.arch}> {tuple(entry.cross_attn.shape)} {entry.cross_attn.dtype}, extras {entry.extras}")
        from graft_core.text.load import build
        from graft_core.text.registry import inspect
        from graft_core.text.run import encode

        want = encode(build(inspect(path), path, layers=k), tiny_recipe, [PROMPTS["video"]]).embeds[0]
        check(torch.equal(entry.cross_attn[0], want.to(torch.bfloat16)), "node output == the recipe's encode of the same file")
        try:
            run(host, [{"id": "te", "node": "LoadTextEncoder",
                        "inputs": {"file": {"path": str(path), "name": path.name, "kind": "text_encoder"}, "family": "h3_image"}},
                       {"id": "img", "node": "TextEncodeMiniMaxH3Image", "inputs": {"clip": {"$from": "te.clip"}, "text": "a cat"}}])
            check(True, "LoadTextEncoder family h3_image -> TextEncodeMiniMaxH3Image runs")
        except Exception as err:  # noqa: BLE001
            check(False, f"h3_image chain: {err}")
    finally:
        _recipes[original.id] = original
        h3_text.RECIPE = original


def file_check(args) -> None:
    """Detection, header dry load and the direction of the AWQ pre_quant_scale on layer 0 of the real encoder."""
    from graft_core.components.quant import read_quant_state
    from graft_core.families.h3.text import RECIPE, SUBTYPE
    from graft_core.text.registry import inspect, needed_layers
    from graft_core_dev.text_check import dry

    info = inspect(args.encoder)
    check(info.subtype == SUBTYPE and info.layers == 50 and not info.has_norm, f"{args.encoder.name}: {info.family} {info.subtype} "
          f"{info.layers} layers hidden {info.hidden} storage {info.storage} quant {info.quant}, final norm {info.has_norm}")
    check(needed_layers(RECIPE, info.layers) == 50, "the H3 recipe builds all 50 layers of the export")
    dry([args.encoder])
    state = read_quant_state(args.encoder, prefixes=["model.layers.0."])
    for key in sorted(state):
        w = state[key]
        pqs = getattr(w, "pre_quant_scale", None)
        if pqs is None:
            continue
        folded = w.dense(torch.float32, "cpu")
        w.pre_quant_scale = None
        raw = w.dense(torch.float32, "cpu")
        w.pre_quant_scale = pqs
        s = pqs.to(torch.float32)
        ls = s.log()

        def col(m):
            return m.pow(2).mean(0).sqrt().clamp_min(1e-12).log()

        def corr(a):
            return float(torch.corrcoef(torch.stack([a, ls]))[0, 1])

        c_raw, c_mul, c_div = corr(col(raw)), corr(col(raw * s)), corr(col(raw / s))
        same = torch.allclose(folded, raw * s, rtol=1e-5, atol=1e-7)
        check(abs(c_mul) < abs(c_div) and same,
              f"{key}: corr(log column rms, log pre_quant_scale): stored {c_raw:+.2f}, folded x*s {c_mul:+.2f}, x/s {c_div:+.2f} "
              f"(s {float(s.min()):.3g}..{float(s.max()):.3g}); the loader multiplies: {same}")
        del raw, folded


def real(args) -> None:
    from graft_core.families.h3.text import LAYER, RECIPE
    from graft_core.text.load import build
    from graft_core.text.registry import inspect, needed_layers
    from graft_core.text.run import encode, plain_text
    from graft_core.text.tokenize import tokenizer

    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    info = inspect(args.encoder)
    enc = build(info, args.encoder, layers=needed_layers(RECIPE, info.layers), device=device)
    load_s = time.time() - t0
    tok = tokenizer(enc.tokenizer_name)
    report = {"file": args.encoder.name, "subtype": info.subtype, "layers_built": enc.built, "device": str(device), "load_s": round(load_s, 1),
              "prompts": {}}
    means = {}
    for name, prompt in PROMPTS.items():
        t1 = time.time()
        got = encode(enc, RECIPE, [prompt]).embeds[0]
        if device.type == "cuda":
            torch.cuda.synchronize()
        enc_s = time.time() - t1
        ids = torch.tensor([tok(RECIPE.render(plain_text(prompt)).text, add_special_tokens=False)["input_ids"]], device=device)
        with torch.inference_mode():
            ref = enc.model(input_ids=ids, output_hidden_states=True).hidden_states[LAYER][0]
        g32, r32 = got.float(), ref.float().to(got.device)
        cos = torch.nn.functional.cosine_similarity(g32, r32, dim=-1)
        row = {"tokens": int(got.shape[0]), "encode_s": round(enc_s, 2), "finite": bool(torch.isfinite(g32).all()),
               "mean": float(g32.mean()), "std": float(g32.std()), "row_norm_mean": float(g32.norm(dim=-1).mean()),
               "first8": [round(float(v), 4) for v in g32[0, :8]], "last_row_first8": [round(float(v), 4) for v in g32[-1, :8]],
               "max_abs_diff_vs_hf_forward": float((g32 - r32).abs().max()), "min_cos_vs_hf_forward": float(cos.min())}
        report["prompts"][name] = row
        means[name] = g32.mean(0)
        check(row["finite"] and row["min_cos_vs_hf_forward"] > 0.999, f"{name}: {row['tokens']} tokens finite, vs plain forward max diff "
              f"{row['max_abs_diff_vs_hf_forward']:.3g}, min cos {row['min_cos_vs_hf_forward']:.5f}, row norm {row['row_norm_mean']:.2f}")
    a = encode(enc, RECIPE, [PROMPTS["video"]]).embeds[0]
    b = encode(enc, RECIPE, [PROMPTS["video"]]).embeds[0]
    report["deterministic"] = bool(torch.equal(a, b))
    names = list(means)
    report["cos_between_prompt_means"] = {f"{x}/{y}": float(torch.nn.functional.cosine_similarity(means[x], means[y], dim=0))
                                          for i, x in enumerate(names) for y in names[i + 1:]}
    if device.type == "cuda":
        report["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    check(report["deterministic"], "same prompt twice: identical")
    (args.out / "fingerprint.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tiny")
    p.add_argument("--tokenizer", type=Path, help="folder of the release tokenizer (tokenizer.json, tokenizer_config.json)")
    p = sub.add_parser("file")
    p.add_argument("encoder", type=Path)
    p = sub.add_parser("real")
    p.add_argument("encoder", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    {"tiny": tiny, "file": file_check, "real": real}[args.cmd](args)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
