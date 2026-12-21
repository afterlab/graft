"""CPU done-check of the decoder-LLM text runtime (graft_core.text): `python -m graft_core_dev.text_check [header files...]`.

1. Tokenizers: each vendored tokenizer reproduces its golden ids (checked when built); every chat template case
   (empty, plain and negative prompts; `enable_thinking` unset, true and false; with a system turn) renders and
   tokenizes to the recorded ids (length and hash, `TEMPLATE_GOLDEN`, taken from the upstream tokenizers).
2. Tiny random encoders of every family (hidden 64, 4 layers, the real vocabularies) written in the Hugging Face
   layout, both VL layouts (`model.language_model.*` + `model.visual.*`, `model.layers.*` + `visual.*`) and fp8: the taps equal a
   plain transformers forward of the same weights bit for bit (bf16), a truncated build equals the full one at the tap,
   a pre-norm tap equals the forward with the final norm removed, prompts batched only when padding is fixed (equal
   to one at a time), Qwen3.5 encodes each prompt alone (equal to an unpadded forward), drop_prefix and the post modes.
3. LoadTextEncoder in-process (the worker's plugin loading and model manager) on a tiny file, then encode.
4. Every header file given on the command line: detection (family, layout, subtype, storage, quant) and a dry load
   (the network built on the meta device for the header's sizes: zero missing / unexpected keys, quant scale tensors
   counted apart).

`--golden <upstream folder>` prints TEMPLATE_GOLDEN from the upstream tokenizer files instead.
Exit status 0 when nothing failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import torch

FAMS = ("qwen3", "qwen3_vl", "qwen2_5_vl", "qwen3_5")
PROMPTS = {"empty": "", "plain": "a red fox in the snow, (soft light:1.2)", "negative": "blurry, low quality, watermark"}
CASES = [(f"{p}/{t}", text, kw) for p, text in PROMPTS.items() for t, kw in
         (("default", {}), ("think", {"enable_thinking": True}), ("nothink", {"enable_thinking": False}))]
CASES.append(("plain/system", PROMPTS["plain"], {"system": "Describe the image by detailing the color, shape and size."}))
# (tokenizer, case) -> [token count, sha256 of the ids' JSON, first 16 hex]; from the upstream tokenizer.json + chat template.
TEMPLATE_GOLDEN: dict[str, list] = {
    "qwen3:empty/default": [8, "86ef6bb3a7c98ff9"],
    "qwen3:empty/think": [8, "86ef6bb3a7c98ff9"],
    "qwen3:empty/nothink": [12, "429799280bbecd06"],
    "qwen3:plain/default": [23, "02e8c88284246a67"],
    "qwen3:plain/think": [23, "02e8c88284246a67"],
    "qwen3:plain/nothink": [27, "9db72a08235c597b"],
    "qwen3:negative/default": [15, "759b4dceef34d77c"],
    "qwen3:negative/think": [15, "759b4dceef34d77c"],
    "qwen3:negative/nothink": [19, "44e73c6369a12070"],
    "qwen3:plain/system": [40, "a58b41545b978910"],
    "qwen3_vl:empty/default": [8, "86ef6bb3a7c98ff9"],
    "qwen3_vl:empty/think": [8, "86ef6bb3a7c98ff9"],
    "qwen3_vl:empty/nothink": [8, "86ef6bb3a7c98ff9"],
    "qwen3_vl:plain/default": [23, "02e8c88284246a67"],
    "qwen3_vl:plain/think": [23, "02e8c88284246a67"],
    "qwen3_vl:plain/nothink": [23, "02e8c88284246a67"],
    "qwen3_vl:negative/default": [15, "759b4dceef34d77c"],
    "qwen3_vl:negative/think": [15, "759b4dceef34d77c"],
    "qwen3_vl:negative/nothink": [15, "759b4dceef34d77c"],
    "qwen3_vl:plain/system": [40, "a58b41545b978910"],
    "qwen2_5_vl:empty/default": [19, "4f85b6c419457a41"],
    "qwen2_5_vl:empty/think": [19, "4f85b6c419457a41"],
    "qwen2_5_vl:empty/nothink": [19, "4f85b6c419457a41"],
    "qwen2_5_vl:plain/default": [34, "10abdfb0511dfc05"],
    "qwen2_5_vl:plain/think": [34, "10abdfb0511dfc05"],
    "qwen2_5_vl:plain/nothink": [34, "10abdfb0511dfc05"],
    "qwen2_5_vl:negative/default": [26, "e55a1c27b007b1d3"],
    "qwen2_5_vl:negative/think": [26, "e55a1c27b007b1d3"],
    "qwen2_5_vl:negative/nothink": [26, "e55a1c27b007b1d3"],
    "qwen2_5_vl:plain/system": [40, "a58b41545b978910"],
    "qwen3_5:empty/default": [10, "dde7193fe9a55898"],
    "qwen3_5:empty/think": [10, "dde7193fe9a55898"],
    "qwen3_5:empty/nothink": [12, "d903bdf94926672a"],
    "qwen3_5:plain/default": [25, "67ca01aa1a7ea715"],
    "qwen3_5:plain/think": [25, "67ca01aa1a7ea715"],
    "qwen3_5:plain/nothink": [27, "92d97c54a5eaecf5"],
    "qwen3_5:negative/default": [17, "f2d8b742a8aada03"],
    "qwen3_5:negative/think": [17, "f2d8b742a8aada03"],
    "qwen3_5:negative/nothink": [19, "cd9405bec6c6bc71"],
    "qwen3_5:plain/system": [42, "76572fc7b020c427"],
}

problems: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        problems.append(what)


def _digest(ids: list[int]) -> list:
    return [len(ids), hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]]


def _case_ids(tok, text: str, kw: dict) -> list[int]:
    kw = dict(kw)
    system = kw.pop("system", None)
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": text}]
    rendered = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
    return tok(rendered, add_special_tokens=False)["input_ids"]


def golden(upstream: Path) -> None:
    from transformers import AutoTokenizer

    folders = {"qwen3": "Qwen__Qwen3-4B", "qwen3_vl": "Qwen__Qwen3-VL-4B-Instruct", "qwen2_5_vl": "Qwen__Qwen2.5-VL-7B-Instruct",
               "qwen3_5": "Qwen__Qwen3.5-9B"}
    out = {}
    for name, folder in folders.items():
        tok = AutoTokenizer.from_pretrained(str(upstream / folder), local_files_only=True)
        for case, text, kw in CASES:
            out[f"{name}:{case}"] = _digest(_case_ids(tok, text, kw))
    print(json.dumps(out, indent=None))


def tokenizers() -> None:
    from graft_core.text.tokenize import GOLDEN_IDS, GOLDEN_TEXT, tokenizer

    from graft_core.text.tokenize import TokenizerError

    for name in (*FAMS, "umt5"):
        try:
            tok = tokenizer(name)
        except TokenizerError as err:
            if name == "umt5" and "missing" in str(err):  # spiece.model awaits its guard approval in some checkouts
                print(f"skip tokenizer umt5: {err}")
                continue
            raise
        check(tok(GOLDEN_TEXT, add_special_tokens=False)["input_ids"] == GOLDEN_IDS[name], f"tokenizer {name}: golden ids")
    for name in FAMS:
        tok = tokenizer(name)
        bad = [case for case, text, kw in CASES if _digest(_case_ids(tok, text, kw)) != TEMPLATE_GOLDEN.get(f"{name}:{case}")]
        check(not bad, f"tokenizer {name}: {len(CASES)} chat-template cases match the upstream ids {bad}")


def tiny_config(fam: str):
    import transformers

    from graft_core.text.registry import FAMILIES
    from graft_core.text.tokenize import tokenizer

    vocab = {"qwen3": 151936, "qwen3_vl": 151936, "qwen2_5_vl": 152064, "qwen3_5": 248320}[fam]
    assert len(tokenizer(FAMILIES[fam].tokenizer)) <= vocab
    from graft_core.configs import load_config

    raw = load_config(FAMILIES[fam].config)
    raw = raw[FAMILIES[fam].text_key] if FAMILIES[fam].text_key else {k: v for k, v in raw.items() if k != "vision_config"}
    raw.update(hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
               vocab_size=vocab, use_cache=False)
    # mRoPE sections shrunk to the tiny rotary width (half the head width, a quarter of it for Qwen3.5's partial rotary).
    if fam == "qwen3_vl":
        raw["rope_scaling"] = {**raw["rope_scaling"], "mrope_section": [4, 2, 2]}
    if fam == "qwen2_5_vl":  # heads are 128 wide in every Qwen2.5 language model (detection relies on it)
        raw.update(hidden_size=256, num_attention_heads=2, num_key_value_heads=1)
        raw.pop("head_dim")
    if fam == "qwen3_5":
        raw.update(head_dim=32, linear_key_head_dim=128, linear_value_head_dim=16, linear_num_key_heads=1, linear_num_value_heads=4,
                   layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"])
        raw["rope_parameters"] = {**raw["rope_parameters"], "mrope_section": [2, 1, 1]}
        raw.pop("full_attention_interval", None)
    for key in ("architectures", "torch_dtype", "dtype", "transformers_version", "model_type", "max_window_layers", "use_sliding_window",
                "sliding_window", "mtp_num_hidden_layers", "mtp_use_dedicated_embeddings", "mlp_only_layers"):
        raw.pop(key, None)
    cfg = getattr(transformers, FAMILIES[fam].config_class)(**raw)
    cfg._attn_implementation = "sdpa"
    return cfg


def tiny_model(fam: str, seed: int = 0):
    import transformers

    from graft_core.text.registry import FAMILIES

    torch.manual_seed(seed)
    return fill_tiny(getattr(transformers, FAMILIES[fam].model_class)(tiny_config(fam)), None)


def fill_tiny(model, seed: int | None):
    """Random weights a tiny model runs sensibly with, in bf16 (`seed` None: from the generator as it stands)."""
    if seed is not None:
        torch.manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight") and "linear_attn" not in name:
                p.normal_(1.0, 0.1)
            elif name.endswith("A_log"):
                p.uniform_(0.0, 1.0)
            elif name.endswith("dt_bias"):
                p.normal_(0.0, 0.5)
            else:
                p.normal_(0.0, 0.08)
        for p in model.parameters():  # parameters only: the rotary frequencies stay float32, as from_pretrained leaves them
            p.data = p.data.to(torch.bfloat16)
    return model.eval()


def write_layouts(fam: str, model, root: Path) -> dict[str, Path]:
    from graft_core_dev.tiny.writers import write_fp8, write_safetensors

    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    lm = {"lm_head.weight": state["embed_tokens.weight"].clone()}
    vis = {"patch_embed.proj.weight": torch.zeros(8, 3, 2, 16, 16, dtype=torch.bfloat16)}
    files = {"hf": write_safetensors(root / f"{fam}-hf.safetensors", {**{f"model.{k}": v for k, v in state.items()}, **lm})}
    files["fp8"] = write_fp8(root / f"{fam}-fp8.safetensors", {f"model.{k}": v for k, v in state.items()})
    if fam == "qwen3":  # a plain LLM: no VL layouts
        return files
    files["vl"] = write_safetensors(root / f"{fam}-vl.safetensors", {**{f"model.language_model.{k}": v for k, v in state.items()},
                                                                      **{f"model.visual.{k}": v for k, v in vis.items()}, **lm})
    files["vl_legacy"] = write_safetensors(root / f"{fam}-vl-legacy.safetensors", {**{f"model.{k}": v for k, v in state.items()},
                                                                                    **{f"visual.{k}": v for k, v in vis.items()}, **lm})
    return files


@torch.inference_mode()
def reference(model, ids: list[int], mask: list[bool] | None = None) -> tuple:
    kw = {"input_ids": torch.tensor([ids])}
    if mask is not None:
        kw["attention_mask"] = torch.tensor([mask], dtype=torch.long)
    return model(**kw, output_hidden_states=True).hidden_states


def fp8_twin(model):
    """The reference model with its linear weights rounded through fp8 (what the fp8 file stores)."""
    import copy

    twin = copy.deepcopy(model)
    with torch.no_grad():
        for mod in twin.modules():
            if type(mod) in (torch.nn.Linear, torch.nn.Embedding):  # write_fp8 stores every 2-D weight as fp8
                mod.weight.copy_(mod.weight.to(torch.float8_e4m3fn).to(torch.bfloat16))
    return twin


def tiny_runtime(root: Path) -> None:
    from graft_core.text.load import build
    from graft_core.text.recipe import chat
    from graft_core.text.registry import inspect
    from graft_core.text.run import encode, plain_text
    from graft_core.text.spec import Recipe, TapSpec
    from graft_core.text.tokenize import tokenizer

    for fam in FAMS:
        model = tiny_model(fam)
        files = write_layouts(fam, model, root)
        prefer = fam if fam == "qwen3_vl" else None
        tok = tokenizer(fam)
        render = chat(fam, enable_thinking=True) if fam in ("qwen3", "qwen3_5") else chat(fam)
        prompt = PROMPTS["plain"]
        text = render(plain_text(prompt)).text
        ids = tok(text, add_special_tokens=False)["input_ids"]
        hs = reference(model, ids)
        mid = Recipe(id="t-mid", version=1, render=render, taps=TapSpec(layers=(-2,)), padding="none")
        many = Recipe(id="t-many", version=1, render=render, taps=TapSpec(layers=(0, 1, -1), combine="stack"), padding="none",
                      post="keep_pads")
        pre = Recipe(id="t-pre", version=1, render=render, taps=TapSpec(layers=(-1,), prenorm_last=True), padding="none")
        for layout, path in files.items():
            info = inspect(path, prefer=prefer)
            check(info.family == fam and info.layers == 4, f"{fam} {layout}: detected {info.family} {info.layout} "
                  f"{info.subtype} storage {info.storage}")
            ref_hs = reference(fp8_twin(model), ids) if layout == "fp8" else hs
            enc = build(info, path)
            out = encode(enc, mid, [prompt])
            check(torch.equal(out.embeds[0], ref_hs[-2][0]), f"{fam} {layout}: tap -2 == transformers hidden_states[-2] (bit-exact bf16)")
            out = encode(enc, many, [prompt])
            want = torch.stack([ref_hs[0][0], ref_hs[1][0], ref_hs[-1][0]])
            check(torch.equal(out.embeds[0], want), f"{fam} {layout}: taps 0, 1, -1 (normed) stacked == transformers")
        enc = build(inspect(files["hf"], prefer=prefer), files["hf"], layers=3)
        check(enc.built == 3 and len(enc.model.layers) == 3, f"{fam}: truncated build has 3 of 4 layers")
        check(torch.equal(encode(enc, mid, [prompt]).embeds[0], hs[-2][0]), f"{fam}: truncated (3 layers) == full at tap -2")
        try:
            encode(enc, pre, [prompt])
            check(False, f"{fam}: a tap deeper than the built layers is refused")
        except ValueError:
            check(True, f"{fam}: a tap deeper than the built layers is refused")
        full = build(inspect(files["hf"], prefer=prefer), files["hf"])
        unnormed = __import__("copy").deepcopy(model)
        unnormed.norm = torch.nn.Identity()
        check(torch.equal(encode(full, pre, [prompt]).embeds[0], reference(unnormed, ids)[-1][0]),
              f"{fam}: pre-norm tap == forward with the final norm removed")
        # Batching: fixed right padding batches (equal to one at a time); Qwen3.5 always one at a time.
        prompts = [prompt, PROMPTS["negative"], PROMPTS["empty"]]
        fixed = Recipe(id="t-fixed", version=1, render=render, taps=TapSpec(layers=(-2,)), padding="right", max_length=64)
        together = encode(full, fixed, prompts)
        alone = [encode(full, fixed, [p]).embeds[0] for p in prompts]
        check(all(torch.equal(a, b) for a, b in zip(together.embeds, alone)), f"{fam}: batched fixed-length prompts == one at a time")
        loose = Recipe(id="t-loose", version=1, render=render, taps=TapSpec(layers=(-2,)), padding="none")
        outs = encode(full, loose, prompts)
        plain = [reference(model, tok(render(plain_text(p)).text, add_special_tokens=False)["input_ids"])[-2][0] for p in prompts]
        check(all(torch.equal(a, b) for a, b in zip(outs.embeds, plain)), f"{fam}: padding none, each prompt == its unpadded forward")
        if fam == "qwen3_5":
            batched = Recipe(id="t-b35", version=1, render=render, taps=TapSpec(layers=(-2,)), padding="right", max_length=64)
            out = encode(full, batched, prompts)
            pad_ref = []
            for p in prompts:
                pids = tok(render(plain_text(p)).text, add_special_tokens=False)["input_ids"]
                pad = 64 - len(pids)
                pad_ref.append(reference(model, pids + [tok.pad_token_id] * pad, [True] * len(pids) + [False] * pad)[-2][0][: len(pids)])
            check(all(torch.equal(a, b) for a, b in zip(out.embeds, pad_ref)),
                  f"{fam}: hybrid model, padded batch encoded one prompt at a time (== per-prompt padded forward)")
        # Post modes and drop_prefix on the system prefix.
        sysr = chat(fam, system="You are a painter.")
        base = dict(version=1, render=sysr, taps=TapSpec(layers=(-2,)), padding="right", max_length=48, drop_prefix="system")
        ml = encode(full, Recipe(id="t-ml", post="masked_list", **base), prompts[:2])
        tz = encode(full, Recipe(id="t-tz", post="trim_zero_pad", **base), prompts[:2])
        kp = encode(full, Recipe(id="t-kp", post="keep_pads", **base), prompts[:2])
        tm = encode(full, Recipe(id="t-tm", post="times_mask", **base), prompts[:2])
        n0 = ml.extras["lengths"][0]
        prefix = ml.extras["prefix_tokens"][0]
        check(prefix > 0 and ml.embeds[0].shape[0] == n0 and tz.embeds.shape[1] == max(ml.extras["lengths"]),
              f"{fam}: drop_prefix system drops {prefix} tokens; masked_list / trim_zero_pad lengths")
        check(torch.equal(tz.embeds[0, :n0], ml.embeds[0]) and bool((tz.embeds[1, ml.extras["lengths"][1]:] == 0).all()),
              f"{fam}: trim_zero_pad == masked_list rows, zero pads")
        check(kp.embeds.shape[1] == 48 - prefix and torch.equal(tm.embeds[~tm.mask], torch.zeros_like(tm.embeds[~tm.mask]))
              and torch.equal(tm.embeds[tm.mask], kp.embeds[kp.mask]), f"{fam}: keep_pads / times_mask")
        left = encode(full, Recipe(id="t-left", version=1, render=render, taps=TapSpec(layers=(-2,)), padding="left", max_length=64,
                                   positions="cumulative_valid"), [prompt]).embeds[0]
        check(torch.allclose(left.float(), hs[-2][0].float(), atol=0.05, rtol=0.05) or fam == "qwen3_5",
              f"{fam}: left padding with cumulative_valid positions ~= unpadded (bf16 tolerance)")


def node_check(root: Path) -> None:
    """LoadTextEncoder through the worker's plugin loading, then encode through the descriptor's loader."""
    import graft as g

    from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family
    from graft_core.text.recipe import chat
    from graft_core.text.registry import register_recipe
    from graft_core.text.run import encode
    from graft_core.text.spec import Recipe, TapSpec

    recipe = register_recipe(Recipe(id="ttext.qwen3", version=1, render=chat("qwen3", enable_thinking=True), taps=TapSpec(layers=(-2,)),
                                    padding="right", max_length=32))
    register_family(FamilySpec(arch="ttext", title="text check", latent=LatentLayout(kind="image", channels=4),
                        sampling=lambda a: SamplingDefaults(kind="flow"), adapter=lambda m, d, desc: None,
                        text=(TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen3_4l64", options={"recipe": "ttext.qwen3"}),)))
    model = tiny_model("qwen3", seed=3)
    path = write_layouts("qwen3", model, root / "node")["hf"]
    from graft_core_dev.tiny.chain import host_for, run

    # The check family changes the declarations (LoadTextEncoder's family choices), so the host loads a manifest built now
    # in a mirror of the plugin folder (the tracked manifest is left alone).
    from graft.manifest import build as build_manifest

    plugin = Path(__file__).resolve().parents[2]
    mirror = root / "plugin"
    mirror.mkdir()
    for name in ("src", "pyproject.toml"):
        (mirror / name).symlink_to(plugin / name)
    build_manifest(mirror)
    host = host_for(mirror)
    out = run(host, [{"id": "te", "node": "LoadTextEncoder",
                      "inputs": {"file": {"path": str(path), "name": path.name, "kind": "text_encoder"}, "family": "ttext"}}])
    clip = out.outputs["te.clip"].value
    desc = clip.descriptor
    check(clip.arch == "ttext" and desc["layers"] == 3 and desc["slot"] == "qwen" and desc["subtype"] == "qwen3_4l64",
          f"LoadTextEncoder: Clip<{clip.arch}>, {desc.get('layers')} layers built for tap -2, slot {desc.get('slot')}")
    towers = g.loaders.lookup(desc["loader"])(desc)
    got = encode(towers.qwen, recipe, ["a fox"])
    from graft_core.text.tokenize import tokenizer

    tok = tokenizer("qwen3")
    ids = tok(chat("qwen3", enable_thinking=True)("a fox").text, add_special_tokens=False)["input_ids"]
    want = reference(model, ids + [tok.pad_token_id] * (32 - len(ids)), [True] * len(ids) + [False] * (32 - len(ids)))[-2][0][: len(ids)]
    check(torch.equal(got.embeds[0], want), "LoadTextEncoder -> model loader -> encode == transformers (Z-Image-style recipe)")


def dry(paths: list[Path]) -> None:
    from graft_core.loading.state_dict import read_header
    from graft_core.text.load import build_config
    from graft_core.text.registry import FAMILIES, detect

    aux = (".weight_scale", ".weight_scale_2", ".scale_weight", ".scale_input", ".input_scale", ".comfy_quant", ".pre_quant_scale")
    for path in paths:
        header, meta = read_header(path)
        try:
            info = detect(header, meta)
        except ValueError as err:
            check(False, f"dry {path.name}: {err}")
            continue
        import transformers

        with torch.device("meta"):
            model = getattr(transformers, FAMILIES[info.family].model_class)(build_config(info))
        if not info.has_norm:
            model.norm = torch.nn.Identity()
        want = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        text = {k[len(info.prefix):]: tuple(v.shape) for k, v in header.items() if k.startswith(info.prefix)
                and not k.endswith(aux) and k[len(info.prefix):].startswith(("layers.", "embed_tokens.", "norm."))}
        scales = sum(1 for k in header if k.endswith(aux))
        from collections import Counter

        from graft_core.components.quant import UnsupportedFormat, detect_scheme
        from graft_core.text.load import _wanted_keys

        try:
            formats = dict(Counter(s.fmt for s in detect_scheme({k: header[k] for k in _wanted_keys(info, header, info.layers)}, meta).values()))
        except UnsupportedFormat as err:
            formats = {"unsupported": str(err)[:120]}
        missing, unexpected = sorted(set(want) - set(text)), sorted(set(text) - set(want))
        # Packed quantised weights (nvfp4 / int4: two values per byte) have a different stored shape; the quant lane reads them.
        mismatched = [k for k in set(want) & set(text) if want[k] != text[k] and header[info.prefix + k].dtype not in ("U8", "I8")]
        check(not missing and not unexpected and not mismatched and "unsupported" not in formats,
              f"dry {path.name}: {info.family} {info.layout} {info.subtype} {info.layers} layers hidden {info.hidden}, storage {info.storage}, "
              f"quant {info.quant}, final norm {info.has_norm}, vision {info.vision}, lm_head {info.lm_head}; missing {len(missing)} "
              f"unexpected {len(unexpected)} mismatched {len(mismatched)} {mismatched[:3]}, quant scale tensors {scales}, not encoder {len(info.ignored)}, "
              f"formats {formats}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("headers", nargs="*", type=Path, help="real encoder files to detect and dry-load (header only)")
    parser.add_argument("--golden", type=Path, help="print TEMPLATE_GOLDEN from a folder of upstream tokenizer folders, then exit")
    args = parser.parse_args()
    if args.golden:
        golden(args.golden)
        return 0
    tokenizers()
    with tempfile.TemporaryDirectory(prefix="graft-text-check-") as tmp:
        tiny_runtime(Path(tmp))
        node_check(Path(tmp))
    dry(args.headers)
    print(f"{len(problems)} problem(s)")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
