"""CPU done-check of the vision inputs of the text runtime (graft_core.text.vision):
`python -m graft_core_dev.vision_check [--upstream <folder of upstream tokenizers>] [header files...]`.

1. Processors: for Qwen2.5-VL, Qwen3-VL and Qwen3.5, the runtime's expansion (vendored tokenizer and processor
   configs) equals the release processor loaded the way the reference pipelines load it (upstream tokenizer folder
   + the same preprocessor configs): token ids, pixel tensors and grids of synthetic pictures (RGB, RGBA, grey, odd
   aspect ratios) and of a video; every picture has `grid.prod() // merge**2` pad tokens.
2. Tiny VL encoders of each family (random weights, text and vision tower) in both VL layouts: picture prompts
   through `text.run.encode` equal transformers' multimodal model forward bit for bit (bf16) at the embedding tap
   (pictures placed), a deepstack layer, the second-to-last layer and the final norm; the tower attaches on the first
   picture; fixed-length batches equal one prompt at a time; vision off and text-only files refuse pictures.
3. diffusers 0.43 oracle with the tiny encoders: `QwenImage21Pipeline._get_qwen_prompt_embeds` (ti2i, two pictures,
   one RGBA) and `QwenImageEditPlusPipeline._get_qwen_prompt_embeds` (two condition pictures at the 384x384 area)
   equal the runtime's recipes (embeddings, masks, `image_pad_mask`, dropped prefix).
4. Image encoders: tiny CLIP ViT (with projection), SigLIP (with head) and SigLIP2 written in the Hugging Face layout:
   `encode_images` equals the transformers model on the release processor's tensors.
5. Picture rules equal the diffusers helpers (Edit-Plus `calculate_dimensions`, MiniMax-H3 `resolve_canvas_size`,
   keyframe stretch / cover crop, reference-video frame sampling).
6. Every header file on the command line: VL files: vision tower dry load (zero missing / unexpected keys, deepstack
   mergers); CLIP / SigLIP files: detection and dry load.

Exit status 0 when nothing failed.
"""

from __future__ import annotations

import argparse
import copy
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import torch

problems: list[str] = []
VL = ("qwen3_vl", "qwen2_5_vl", "qwen3_5")
UPSTREAM = {"qwen3_vl": "Qwen__Qwen3-VL-4B-Instruct", "qwen2_5_vl": "Qwen__Qwen2.5-VL-7B-Instruct", "qwen3_5": "Qwen__Qwen3.5-9B"}


def check(ok: bool, what: str) -> None:
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        problems.append(what)


def pictures():
    from PIL import Image

    rng = np.random.RandomState(7)
    rgb = Image.fromarray((rng.rand(480, 640, 3) * 255).astype(np.uint8))
    odd = Image.fromarray((rng.rand(37, 501, 3) * 255).astype(np.uint8))
    tall = Image.fromarray((rng.rand(1001, 333, 3) * 255).astype(np.uint8))
    rgba = np.concatenate([(rng.rand(200, 300, 3) * 255), np.tile(np.linspace(0, 255, 300), (200, 1))[..., None]], -1)
    rgba = Image.fromarray(rgba.astype(np.uint8), "RGBA")
    grey = torch.rand(1, 96, 128, 1)  # a Graft image value (float, one channel)
    return {"rgb 640x480": rgb, "odd 501x37": odd, "tall 333x1001": tall, "rgba 300x200": rgba, "grey tensor 128x96": grey}


def video():
    return (np.random.RandomState(3).rand(6, 90, 160, 3) * 255).astype(np.uint8)


def reference_processor(fam: str, upstream: Path):
    """The release processor as a pipeline loads it: the upstream tokenizer folder with the release's preprocessor
    configs next to it (copied into a scratch folder)."""
    import shutil

    import transformers

    from graft_core.configs import config_dir
    from graft_core.text.vision.processing import FOLDERS

    folder = Path(tempfile.mkdtemp(prefix=f"vc-{fam}-"))
    for f in (upstream / UPSTREAM[fam]).iterdir():
        if f.is_file() and f.suffix in (".json", ".txt", ".jinja") and f.name != "config.json":
            shutil.copy(f, folder / f.name)
    src = config_dir(FOLDERS[fam][0])
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        if (src / name).is_file():
            shutil.copy(src / name, folder / name)
    return getattr(transformers, FOLDERS[fam][1]).from_pretrained(str(folder), local_files_only=True)


def processors(upstream: Path | None) -> None:
    from graft_core.text.vision.processing import IMAGE, VIDEO, expand, merge_size, to_pil, tokens_per_image

    pics = pictures()
    for fam in VL:
        ref = reference_processor(fam, upstream) if upstream else None
        for name, pic in pics.items():
            text = f"Picture 1: {IMAGE}a red fox"
            ids, types_, vision = expand(fam, text, [pic])
            grid = vision["image_grid_thw"][0]
            n = sum(1 for t in types_ if t == 1)
            check(n == tokens_per_image(grid, merge_size(fam)), f"{fam} {name}: {n} pad tokens == grid {grid.tolist()} prod // merge^2")
            if ref is not None:
                want = ref(text=[text], images=[to_pil(pic).convert("RGB")], return_tensors="pt")
                same = (ids == want["input_ids"][0].tolist() and torch.equal(vision["pixel_values"], want["pixel_values"])
                        and torch.equal(vision["image_grid_thw"], want["image_grid_thw"]))
                check(same, f"{fam} {name}: ids, pixel_values, grid == the release processor from the upstream folder")
        clip = video()
        text = f"Video: {VIDEO} what happens"
        ids, types_, vision = expand(fam, text, [], [clip], fps=24.0)
        grid = vision["video_grid_thw"][0]
        check(int(grid[0]) == 3 and sum(1 for t in types_ if t == 2) == tokens_per_image(grid, merge_size(fam)),
              f"{fam} video 6x90x160: grid {grid.tolist()}, {sum(1 for t in types_ if t == 2)} video pad tokens")
        if ref is not None:
            meta = [{"fps": 24.0, "total_num_frames": 6, "frames_indices": list(range(6))}]
            want = ref(text=[text], videos=[clip], do_sample_frames=False, video_metadata=meta, return_tensors="pt")
            check(ids == want["input_ids"][0].tolist() and torch.equal(vision["pixel_values_videos"], want["pixel_values_videos"]),
                  f"{fam} video: ids (timestamps included) and pixel_values_videos == the release processor")


# ---- tiny VL encoders ------------------------------------------------------------------------------------------

def tiny_vl(fam: str, seed: int = 0):
    """A tiny multimodal model of the family (text model as text_check's, sections fitted as the runtime fits them)."""
    import transformers

    from graft_core.configs import load_config
    from graft_core.text.load import fit_mrope
    from graft_core.text.vision.towers import TOKEN_KEYS, VL_CLASSES
    from graft_core_dev.text_check import tiny_config

    text = tiny_config(fam).to_dict()
    vendor = load_config(VL_CLASSES[fam][2])
    vtext = vendor.get("text_config", vendor)
    for key in ("rope_parameters", "rope_scaling"):
        src = vtext.get(key) or {}
        if isinstance(text.get("rope_parameters"), dict) and "mrope_section" in src:
            text["rope_parameters"] = {**text["rope_parameters"], "mrope_section": list(src["mrope_section"])}
    fit_mrope(text, text["head_dim"] if text.get("head_dim") else text["hidden_size"] // text["num_attention_heads"])
    hidden = text["hidden_size"]
    if fam == "qwen3_vl":
        vis = dict(depth=24, hidden_size=64, intermediate_size=96, num_heads=1, out_hidden_size=hidden, patch_size=16, temporal_patch_size=2,
                   spatial_merge_size=2, num_position_embeddings=64, deepstack_visual_indexes=[5, 11, 17], hidden_act="gelu_pytorch_tanh")
    elif fam == "qwen3_5":
        vis = dict(depth=2, hidden_size=64, intermediate_size=96, num_heads=1, out_hidden_size=hidden, patch_size=16, temporal_patch_size=2,
                   spatial_merge_size=2, num_position_embeddings=64, deepstack_visual_indexes=[], hidden_act="gelu_pytorch_tanh")
    else:
        vis = dict(depth=8, hidden_size=64, intermediate_size=96, num_heads=1, out_hidden_size=hidden, patch_size=14, temporal_patch_size=2,
                   spatial_merge_size=2, window_size=112, fullatt_block_indexes=[7, 15, 23, 31], hidden_act="silu", in_chans=3,
                   tokens_per_second=2)
    model_cls, config_cls, _folder = VL_CLASSES[fam]
    cfg = getattr(transformers, config_cls)(text_config=text, vision_config=vis, **{k: vendor[k] for k in TOKEN_KEYS if k in vendor})
    for c in (cfg, cfg.text_config, cfg.vision_config):
        c._attn_implementation = "sdpa"
    torch.manual_seed(seed)
    model = getattr(transformers, model_cls)(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(("norm.weight", "norm1.weight", "norm2.weight", "ln_q.weight")) and "linear_attn" not in name:
                p.normal_(1.0, 0.1)
            elif name.endswith("A_log"):
                p.uniform_(0.0, 1.0)
            elif name.endswith("dt_bias"):
                p.normal_(0.0, 0.5)
            else:
                p.normal_(0.0, 0.08)
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16)
    return model.eval()


def write_vl(fam: str, model, root: Path) -> dict[str, Path]:
    from graft_core_dev.tiny.writers import write_safetensors

    state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    text = {k[len("language_model."):]: v for k, v in state.items() if k.startswith("language_model.")}
    vis = {k[len("visual."):]: v for k, v in state.items() if k.startswith("visual.")}
    lm = {"lm_head.weight": text["embed_tokens.weight"].clone()}
    return {
        "vl": write_safetensors(root / f"{fam}-tvl.safetensors", {**{f"model.language_model.{k}": v for k, v in text.items()},
                                                                 **{f"model.visual.{k}": v for k, v in vis.items()}, **lm}),
        "vl_legacy": write_safetensors(root / f"{fam}-tvl-legacy.safetensors", {**{f"model.{k}": v for k, v in text.items()},
                                                                               **{f"visual.{k}": v for k, v in vis.items()}, **lm}),
        "text_only": write_safetensors(root / f"{fam}-ttext.safetensors", {f"model.{k}": v for k, v in text.items()}),
    }


@torch.inference_mode()
def vl_reference(model, fam: str, text: str, pics: list, prenorm: bool = False):
    from graft_core.text.vision.processing import processor, to_pil

    inputs = processor(fam)(text=[text], images=[to_pil(p).convert("RGB") for p in pics] or None, return_tensors="pt")
    m = model
    if prenorm:
        m = copy.deepcopy(model)
        m.language_model.norm = torch.nn.Identity()
    out = m(**inputs, output_hidden_states=True)
    return out.hidden_states, inputs


def tiny_vl_runtime(root: Path, families: tuple[str, ...] = VL) -> None:
    from graft_core.text.load import build
    from graft_core.text.recipe import template
    from graft_core.text.registry import inspect
    from graft_core.text.run import encode, encode_ids
    from graft_core.text.spec import Recipe, TapSpec
    from graft_core.text.vision.processing import IMAGE, processor, to_pil

    pics = list(pictures().values())[:2]
    tmpl = "<|im_start|>system\nDescribe.<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
    render = template(tmpl, image_block="Picture {i}: " + IMAGE)
    prompt = "a red fox in the snow"
    text = render(prompt, pics).text
    for fam in families:
        model = tiny_vl(fam)
        files = write_vl(fam, model, root)
        hs, _inputs = vl_reference(model, fam, text, pics)
        hs_pre, _ = vl_reference(model, fam, text, pics, prenorm=True)
        deep = 2 if fam == "qwen3_vl" else 1
        recipes = {
            "embed": (Recipe(id="v-e", version=1, render=render, taps=TapSpec(layers=(0,))), hs[0][0]),
            f"layer {deep}": (Recipe(id="v-d", version=1, render=render, taps=TapSpec(layers=(deep,))), hs[deep][0]),
            "-2": (Recipe(id="v-m", version=1, render=render, taps=TapSpec(layers=(-2,))), hs[-2][0]),
            "-1 normed": (Recipe(id="v-n", version=1, render=render, taps=TapSpec(layers=(-1,))), hs[-1][0]),
            "-1 pre-norm": (Recipe(id="v-p", version=1, render=render, taps=TapSpec(layers=(-1,), prenorm_last=True)), hs_pre[-1][0]),
        }
        for layout in ("vl", "vl_legacy"):
            info = inspect(files[layout], prefer=fam)
            enc = build(info, files[layout])
            check(enc.visual is None, f"{fam} {layout}: built without the vision tower ({info.layout})")
            for name, (recipe, want) in recipes.items():
                out = encode(enc, recipe, [prompt], images=[pics])
                got = out.embeds[0]
                check(got.shape == want.shape and torch.equal(got, want), f"{fam} {layout}: pictures, tap {name} == transformers "
                      f"multimodal forward (bit-exact bf16, {tuple(got.shape)})")
            check(enc.visual is not None, f"{fam} {layout}: vision tower attached on the first picture")
        enc = build(inspect(files["vl"], prefer=fam), files["vl"], vision=True)
        ml = encode(enc, recipes["-2"][0], [prompt], images=[pics])
        ipm = ml.extras["image_pad_mask"][0]
        ids = processor(fam)(text=[text], images=[to_pil(p).convert("RGB") for p in pics], return_tensors="pt")["input_ids"][0]
        check(torch.equal(ipm, ids == processor(fam).tokenizer.convert_tokens_to_ids("<|image_pad|>")),
              f"{fam}: image_pad_mask marks the {int(ipm.sum())} picture tokens")
        direct = encode_ids(enc, ids.tolist(), TapSpec(layers=(-2,)), vision={k: v for k, v in _inputs.items() if k in ("pixel_values", "image_grid_thw")})
        check(torch.equal(direct.embeds, hs[-2][0]), f"{fam}: encode_ids on the expanded ids == transformers")
        # Fixed-length batch of two picture prompts == one at a time (not for the hybrid Qwen3.5: always one at a time).
        fixed = Recipe(id="v-f", version=1, render=render, taps=TapSpec(layers=(-2,)), padding="right", max_length=640, post="keep_pads")
        prompts = [prompt, "a blue boat"]
        together = encode(enc, fixed, prompts, images=[pics[:1], pics[1:2]])
        alone = [encode(enc, fixed, [p], images=[i]) for p, i in zip(prompts, [pics[:1], pics[1:2]])]
        check(all(torch.equal(together.embeds[k], alone[k].embeds[0]) for k in range(2)),
              f"{fam}: two picture prompts at fixed length, batched == one at a time")
        text_only = build(inspect(files["text_only"], prefer=fam), files["text_only"])
        try:
            encode(text_only, recipes["-2"][0], [prompt], images=[pics])
            check(False, f"{fam}: a file without a vision tower refuses pictures")
        except ValueError as err:
            check("vision tower" in str(err), f"{fam}: a file without a vision tower refuses pictures ({err})")
        off = build(inspect(files["vl"], prefer=fam), files["vl"])
        off.vision_policy = "off"
        try:
            encode(off, recipes["-2"][0], [prompt], images=[pics])
            check(False, f"{fam}: vision off refuses pictures")
        except ValueError:
            check(True, f"{fam}: vision off refuses pictures")
        plain = encode(enc, recipes["-2"][0], [prompt])
        check(plain.embeds[0].shape[0] < ml.embeds[0].shape[0] and "image_pad_mask" not in plain.extras,
              f"{fam}: a prompt without pictures runs the text path")


# ---- diffusers oracle ------------------------------------------------------------------------------------------

def _pipe_self(cls, **attrs):
    ns = types.SimpleNamespace(_execution_device=torch.device("cpu"), **attrs)
    ns._extract_masked_hidden = lambda h, m: cls._extract_masked_hidden(ns, h, m)
    return ns


def oracle(upstream: Path | None) -> None:
    import transformers
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import CONDITION_IMAGE_SIZE, QwenImageEditPlusPipeline, calculate_dimensions
    from diffusers.pipelines.qwenimage21.pipeline_qwenimage21 import QwenImage21Pipeline
    from diffusers.image_processor import VaeImageProcessor

    from graft_core.text.load import build
    from graft_core.text.recipe import template
    from graft_core.text.registry import inspect
    from graft_core.text.run import encode
    from graft_core.text.spec import Recipe, TapSpec
    from graft_core.text.vision import resize
    from graft_core.text.vision.processing import IMAGE, processor

    root = Path(tempfile.mkdtemp(prefix="vc-oracle-"))
    pics = pictures()
    # Qwen-Image 2.1 ti2i: two pictures, one of them RGBA (composited over white for the encoder).
    fam = "qwen3_vl"
    model = tiny_vl(fam, seed=1)
    files = write_vl(fam, model, root)
    te = transformers.Qwen3VLForConditionalGeneration(model.config)
    te.model = model
    te.lm_head.to(torch.bfloat16)
    te = te.eval()
    proc = reference_processor(fam, upstream) if upstream else processor(fam)
    sys_prompt = "Comprehend and analyze the provided prompt."
    t2i = f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n{{}}<|im_end|>\n<|im_start|>assistant\n"
    ti2i = (f"<|im_start|>system\n{sys_prompt}<|im_end|>\n<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>{{}}"
            f"<|im_end|>\n<|im_start|>assistant\n")
    drop = len(proc.apply_chat_template([{"role": "system", "content": [{"type": "text", "text": sys_prompt}]}], tokenize=True, return_dict=False)[0])
    ns = _pipe_self(QwenImage21Pipeline, processor=proc, text_encoder=te, prompt_template_t2i=t2i, prompt_template_ti2i=ti2i, _drop_idx=drop,
                    _img_token_id=proc.tokenizer.encode("<|image_pad|>")[0])
    images = [pics["rgb 640x480"], pics["rgba 300x200"]]
    block = "<image{i}>" + IMAGE
    ti2i_ours = ti2i.replace("<image1><|vision_start|><|image_pad|><|vision_end|>", "")
    recipe = Recipe(id="o-qi21", version=1, render=template(t2i, image_block=block, joiner=" ", image_text=ti2i_ours, image_rule=resize.on_white),
                    taps=TapSpec(layers=(-1,), prenorm_last=True), drop_prefix=drop, post="trim_zero_pad")
    enc = build(inspect(files["vl"], prefer=fam), files["vl"])
    for prompt in ("a fox on a red sofa", "replace the sky with a storm"):
        with torch.inference_mode():
            emb, mask, ipm = QwenImage21Pipeline._get_qwen_prompt_embeds(ns, prompt=[prompt], image=images)
        out = encode(enc, recipe, [prompt], images=[images])
        check(torch.equal(out.embeds, emb) and torch.equal(out.mask.long(), mask) and torch.equal(out.extras["image_pad_mask"], ipm),
              f"QI 2.1 ti2i {prompt!r}: embeds {tuple(out.embeds.shape)}, mask, image_pad_mask ({int(ipm.sum())} picture tokens) "
              f"== diffusers (dropped {drop})")
        with torch.inference_mode():
            emb_t, mask_t, _ = QwenImage21Pipeline._get_qwen_prompt_embeds(ns, prompt=[prompt], image=None)
        out_t = encode(enc, recipe, [prompt])
        check(torch.equal(out_t.embeds, emb_t), f"QI 2.1 t2i {prompt!r}: no pictures == diffusers t2i")
    # Batched CFG pair (diffusers pads left and runs both together): equal up to batching numerics.
    with torch.inference_mode():
        emb2, mask2, ipm2 = QwenImage21Pipeline._get_qwen_prompt_embeds(ns, prompt=["a fox", "blurry"], image=images)
    out2 = encode(enc, recipe, ["a fox", "blurry"], images=[images, images])
    diff = (out2.embeds.float() - emb2.float()).abs().max().item()
    check(torch.equal(out2.mask.long(), mask2) and torch.equal(out2.extras["image_pad_mask"], ipm2) and diff < 0.05,
          f"QI 2.1 ti2i two prompts: masks equal, embeds max |diff| {diff:.2e} vs diffusers' left-padded batch")
    # Qwen-Image Edit-Plus (Qwen2.5-VL): condition pictures at the 384x384 area, "Picture i: " blocks, prefix 64 dropped.
    fam = "qwen2_5_vl"
    model = tiny_vl(fam, seed=2)
    files = write_vl(fam, model, root)
    te = transformers.Qwen2_5_VLForConditionalGeneration(model.config)
    te.model = model
    te.lm_head.to(torch.bfloat16)
    te = te.eval()
    proc = reference_processor(fam, upstream) if upstream else processor(fam)
    tmpl = ("<|im_start|>system\nDescribe the key features of the input image (color, shape, size, texture, objects, background), then "
            "explain how the user's text instruction should alter or modify the image. Generate a new image that meets the user's "
            "requirements while maintaining consistency with the original input where appropriate.<|im_end|>\n<|im_start|>user\n{}"
            "<|im_end|>\n<|im_start|>assistant\n")
    # diffusers 0.43's Edit-Plus does not pass the processor's mm_token_type_ids, so under transformers 5 the model
    # cannot build the 3-axis picture positions and falls back to 1-D ones (transformers 4 derived them from the ids,
    # as the release was trained). The oracle passes them, as QwenImage21Pipeline does; the as-is result is reported.
    from graft_core.text.vision.processing import token_types

    def _with_types(**kw):
        kw["mm_token_type_ids"] = torch.tensor([token_types(fam, row.tolist()) for row in kw["input_ids"]])
        return te(**kw)

    with_types = type("WithTypes", (), {"dtype": torch.bfloat16, "__call__": lambda self, **kw: _with_types(**kw)})()

    ns = _pipe_self(QwenImageEditPlusPipeline, processor=proc, text_encoder=with_types, prompt_template_encode=tmpl, prompt_template_encode_start_idx=64)
    ns_as_is = _pipe_self(QwenImageEditPlusPipeline, processor=proc, text_encoder=te, prompt_template_encode=tmpl, prompt_template_encode_start_idx=64)
    vae_proc = VaeImageProcessor(vae_scale_factor=16)
    cond = []
    for img in (pics["rgb 640x480"], pics["tall 333x1001"]):
        w, h = calculate_dimensions(CONDITION_IMAGE_SIZE, img.size[0] / img.size[1])
        cond.append(vae_proc.resize(img, h, w))
    recipe = Recipe(id="o-ep", version=1, render=template(tmpl, image_block="Picture {i}: " + IMAGE, image_rule=resize.area),
                    taps=TapSpec(layers=(-1,)), drop_prefix=64, post="trim_zero_pad")
    enc = build(inspect(files["vl_legacy"], prefer=fam), files["vl_legacy"])
    prompt = "make the fox wear a scarf"
    with torch.inference_mode():
        emb, mask = QwenImageEditPlusPipeline._get_qwen_prompt_embeds(ns, prompt=[prompt], image=cond)
    out = encode(enc, recipe, [prompt], images=[[pics["rgb 640x480"], pics["tall 333x1001"]]])
    check(torch.equal(out.embeds, emb) and torch.equal(out.mask.long(), mask),
          f"Edit-Plus two pictures: embeds {tuple(out.embeds.shape)} and mask == diffusers with the processor's token types "
          f"(384x384 area rule, prefix 64 dropped)")
    with torch.inference_mode():
        emb_as_is, _ = QwenImageEditPlusPipeline._get_qwen_prompt_embeds(ns_as_is, prompt=[prompt], image=cond)
    print(f"note Edit-Plus: diffusers 0.43 as is (no token types: 1-D positions under transformers 5) differs by max "
          f"{(emb_as_is.float() - out.embeds.float()).abs().max().item():.3f} (the runtime keeps the release's 3-axis positions)")


# ---- image encoders --------------------------------------------------------------------------------------------

def image_encoders(root: Path) -> None:
    import transformers

    from graft_core.text.vision.towers import encode_images, image_encoder_processor, load_image_encoder
    from graft_core_dev.tiny.writers import write_safetensors

    pics = [pictures()["rgb 640x480"], pictures()["tall 333x1001"]]
    cases = {
        "clip": (transformers.CLIPVisionModelWithProjection, transformers.CLIPVisionConfig(
            hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=16, patch_size=14, image_size=224, projection_dim=32,
            hidden_act="gelu", layer_norm_eps=1e-5)),
        "siglip": (transformers.SiglipVisionModel, transformers.SiglipVisionConfig(
            hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=16, patch_size=14, image_size=384)),
        "siglip2": (transformers.Siglip2VisionModel, transformers.Siglip2VisionConfig(
            hidden_size=64, intermediate_size=128, num_hidden_layers=3, num_attention_heads=16, patch_size=16, num_patches=256)),
    }
    for kind, (cls, cfg) in cases.items():
        cfg._attn_implementation = "sdpa"
        torch.manual_seed(5)
        model = cls(cfg).eval()
        with torch.no_grad():
            for _n, p in model.named_parameters():
                p.add_(torch.randn_like(p) * 0.02)
        path = write_safetensors(root / f"{kind}.safetensors", {k: v.detach().clone().to(torch.float16) for k, v in model.state_dict().items()})
        enc = load_image_encoder(path)
        check(enc.info.kind == kind and enc.info.layers == 3, f"image encoder {kind}: detected {enc.info.kind}, {enc.info.layers} layers, "
              f"{enc.info.positions} positions")
        ref = copy.deepcopy(model).to(torch.float16).float().requires_grad_(False)  # same attention path as the runtime's
        inputs = image_encoder_processor(kind)(images=[p.convert("RGB") for p in pics], return_tensors="pt")
        with torch.inference_mode():
            want = ref(**inputs, output_hidden_states=True)
        got = encode_images(enc, pics, hidden_layer=-2)
        ok = torch.equal(got["last_hidden_state"], want.last_hidden_state) and torch.equal(got["hidden"], want.hidden_states[-2])
        if kind == "clip":
            ok = ok and torch.equal(got["image_embeds"], want.image_embeds)
        if kind == "siglip":
            ok = ok and torch.equal(got["pooled"], want.pooler_output)
        check(ok, f"image encoder {kind}: last hidden state, hidden_states[-2]{', projection' if kind == 'clip' else ''} == transformers "
              f"(float32, {tuple(got['last_hidden_state'].shape)})")


# ---- rules -----------------------------------------------------------------------------------------------------

def rules() -> None:
    from diffusers.modular_pipelines.minimax_h3.encoders import MiniMaxH3Ref2VATextEncoderStep
    from diffusers.modular_pipelines.minimax_h3.modular_pipeline import resolve_canvas_size
    from diffusers.pipelines.qwenimage.pipeline_qwenimage_edit_plus import calculate_dimensions
    from PIL import Image

    from graft_core.text.vision import resize

    sizes = [(640, 480), (501, 37), (333, 1001), (1920, 1080), (1080, 1920), (1024, 1024), (777, 555)]
    check(all(resize.area_size(w, h) == calculate_dimensions(384 * 384, w / h) for w, h in sizes),
          "Edit-Plus area size == diffusers calculate_dimensions on 7 aspect ratios")
    h3 = [(w, h) for w, h in sizes if 0.25 <= w / h <= 4]
    check(all(resize.h3_canvas(w, h) == resolve_canvas_size(w, h, 32, 768, 768 * 1344) for w, h in h3),
          f"MiniMax-H3 canvas == diffusers resolve_canvas_size on {len(h3)} aspect ratios")
    rng = np.random.RandomState(11)
    first, second = (Image.fromarray((rng.rand(h, w, 3) * 255).astype(np.uint8)) for w, h in ((1280, 720), (500, 700)))
    frames, height, width = resize.h3_keyframes([first, second])
    want = second.resize((max(width, round(500 * max(width / 500, height / 700))), max(height, round(700 * max(width / 500, height / 700)))),
                         Image.Resampling.LANCZOS)
    left, top = max(0, (want.size[0] - width) // 2), max(0, (want.size[1] - height) // 2)
    want = want.crop((left, top, left + width, top + height))
    check(frames[0].size == (width, height) and np.array_equal(np.asarray(frames[1]), np.asarray(want)),
          f"MiniMax-H3 keyframes on {width}x{height}: first stretched, second cover-cropped as the reference")
    own = [resize.h3_keyframes([Image.new("RGB", s)])[1:] for s in h3]
    check(all(1 / 1.1 < (w * ch) / (h * cw) < 1.1 for (w, h), (ch, cw) in zip(h3, own)), "MiniMax-H3: a picture is close to its own canvas (stretched)")
    square = first.crop((0, 0, 720, 720))
    squashed = np.asarray(square.resize((640, 384), Image.Resampling.LANCZOS))
    got = [np.asarray(p) for p in resize.h3_keyframes([square, square], 384, 640)[0]]
    near = np.asarray(resize.h3_keyframes([first], 384, 672)[0][0])
    check(np.array_equal(got[0], got[1]) and not np.array_equal(got[0], squashed)
          and np.array_equal(near, np.asarray(first.resize((672, 384), Image.Resampling.LANCZOS))),
          "MiniMax-H3 first keyframe on a given canvas: cover-cropped when its shape differs, stretched when it is close")
    vid = (rng.rand(53, 8, 8, 3) * 255).astype(np.uint8)
    got = resize.h3_video_frames(vid, 24.0, 2.0, 2)
    ref = MiniMaxH3Ref2VATextEncoderStep._sample_video_condition_frames(vid, 24.0, 2.0, 2)
    check(len(got[0]) == len(ref[0]) and got[1] == ref[1] and all(np.array_equal(a, b) for a, b in zip(got[0], ref[0])),
          f"MiniMax-H3 reference video: {len(got[0])} frames, timestamps {got[1]} == the reference sampling")


def headers(paths: list[str]) -> None:
    from graft_core.loading.state_dict import read_header
    from graft_core.text.registry import NotAnEncoder, detect
    from graft_core.text.vision.towers import detect_image_encoder, dry_vision, image_encoder_config

    for p in paths:
        header, meta = read_header(p)
        name = Path(p).name
        try:
            info = detect(header, meta)
        except NotAnEncoder:
            info = None
        if info is not None:
            if not info.vision:
                print(f"skip {name}: {info.subtype} has no vision tower")
                continue
            missing, unexpected, deep = dry_vision(info.family, header)
            check(not missing and not unexpected, f"dry vision {name}: {info.subtype} tower, missing {len(missing)} {missing[:4]} "
                  f"unexpected {len(unexpected)} {unexpected[:4]}, deepstack mergers {deep}")
            continue
        import transformers

        from graft_core.loading.meta import empty_module
        from graft_core.text.vision.towers import IMAGE_ENCODERS, module_prefix

        enc = detect_image_encoder(header)
        cfg = image_encoder_config(enc)
        cls = IMAGE_ENCODERS[enc.kind][0] if enc.kind != "clip" or enc.projection else "CLIPVisionModel"
        model = empty_module(lambda: getattr(transformers, cls)(cfg))
        expected = set(model.state_dict())
        root = enc.prefix[: -len("vision_model.")] if enc.prefix.endswith("vision_model.") else enc.prefix
        into = module_prefix(expected)
        have = {into + k[len(enc.prefix):] for k in header if k.startswith(enc.prefix)} - {into + "embeddings.position_ids"}
        have |= {"visual_projection.weight"} if (root + "visual_projection.weight") in header else set()
        check(expected == have, f"dry image encoder {name}: {enc.kind}, {enc.layers} layers, hidden {enc.hidden}, {enc.positions} positions, "
              f"projection {enc.projection}, head {enc.head}; missing {len(expected - have)} unexpected {len(have - expected)}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", type=Path, help="folder of the upstream tokenizer folders (Qwen__Qwen3-VL-4B-Instruct, ...)")
    ap.add_argument("--only", default="processors,tiny,oracle,encoders,rules,headers", help="sections to run (comma list)")
    ap.add_argument("--families", default=",".join(VL), help="VL families of the tiny section")
    ap.add_argument("headers", nargs="*")
    args = ap.parse_args()
    torch.set_num_threads(8)
    root = Path(tempfile.mkdtemp(prefix="vision-check-"))
    only = set(args.only.split(","))
    if args.upstream is None:
        print("note: no --upstream folder: processors are compared with the vendored tokenizer only")
    if "processors" in only:
        processors(args.upstream)
    if "tiny" in only:
        tiny_vl_runtime(root, tuple(args.families.split(",")))
    if "oracle" in only:
        oracle(args.upstream)
    if "encoders" in only:
        image_encoders(root)
    if "rules" in only:
        rules()
    if "headers" in only:
        headers(args.headers)
    print(f"{len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
