"""Florence-2 (Microsoft, MIT) captioning, detection and OCR on transformers' native `florence2` classes.

The original release (the layout of the `microsoft/Florence-2-*` repositories, written for remote code) is read as it is:
its config and weight names are translated to the native model (no `trust_remote_code`). A file already in the native
layout loads too. The tokenizer is the BART one beside the file plus the 1024 extra tokens the release adds (24 task tokens,
1000 location tokens); the picture is resized to 768 x 768 and handed to the model as 577 leading embeddings, as the release does.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
from graft import module_device
from torch import nn

SIZE = 768
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
BINS = 1000
TASK_TOKENS = ["<od>", "</od>", "<ocr>", "</ocr>", "<cap>", "</cap>", "<ncap>", "</ncap>", "<dcap>", "</dcap>", "<grounding>",
               "</grounding>", "<seg>", "</seg>", "<sep>", "<region_cap>", "</region_cap>", "<region_to_desc>", "</region_to_desc>",
               "<proposal>", "</proposal>", "<poly>", "</poly>", "<and>"]
LOC_TOKENS = [f"<loc_{i}>" for i in range(BINS)]

# task -> (prompt, input kind): input is "" (none), "text" (a phrase or caption) or "box" (x1,y1,x2,y2 in pixels)
TASKS: dict[str, tuple[str, str]] = {
    "caption": ("What does the image describe?", ""),
    "detailed_caption": ("Describe in detail what is shown in the image.", ""),
    "more_detailed_caption": ("Describe with a paragraph what is shown in the image.", ""),
    "object_detection": ("Locate the objects with category name in the image.", ""),
    "dense_region_caption": ("Locate the objects in the image, with their descriptions.", ""),
    "region_proposal": ("Locate the region proposals in the image.", ""),
    "ocr": ("What is the text in the image?", ""),
    "ocr_with_region": ("What is the text in the image, with regions?", ""),
    "phrase_grounding": ("Locate the phrases in the caption: {input}", "text"),
    "open_vocabulary_detection": ("Locate {input} in the image.", "text"),
    "region_to_category": ("What is the region {input}?", "box"),
    "region_to_description": ("What does the region {input} describe?", "box"),
    "region_to_ocr": ("What text is in the region {input}?", "box"),
}
TEXT_TASKS = {"caption", "detailed_caption", "more_detailed_caption", "ocr", "region_to_category", "region_to_description", "region_to_ocr"}
QUAD_TASKS = {"ocr_with_region"}


# ---- config and weights of the original layout ----

_TEXT_KEYS = ("vocab_size", "d_model", "encoder_layers", "decoder_layers", "encoder_attention_heads", "decoder_attention_heads",
              "encoder_ffn_dim", "decoder_ffn_dim", "activation_function", "max_position_embeddings", "scale_embedding", "init_std",
              "bos_token_id", "eos_token_id", "pad_token_id", "decoder_start_token_id", "forced_eos_token_id", "forced_bos_token_id",
              "no_repeat_ngram_size", "num_beams", "early_stopping", "add_bias_logits", "add_final_layer_norm", "normalize_before")


def native_config(raw: dict[str, Any]):
    """A native `Florence2Config` from a config.json: the original remote-code one (`dim_embed`, `davit`) or a native one."""
    from transformers import Florence2Config

    vision, text = dict(raw["vision_config"]), dict(raw["text_config"])
    if "dim_embed" in vision:  # original layout
        vision = {"embed_dim": vision["dim_embed"], "num_heads": vision["num_heads"], "num_groups": vision["num_groups"],
                  "depths": vision["depths"], "patch_size": vision["patch_size"], "patch_stride": vision["patch_stride"],
                  "patch_padding": vision["patch_padding"], "patch_prenorm": vision["patch_prenorm"],
                  "window_size": vision.get("window_size", 12), "projection_dim": vision["projection_dim"],
                  "max_position_embeddings": vision.get("image_pos_embed", {}).get("max_pos_embeddings", 50),
                  "max_temporal_embeddings": vision.get("visual_temporal_embedding", {}).get("max_temporal_embeddings", 100),
                  "drop_path_rate": 0.0}
        text = {k: text[k] for k in _TEXT_KEYS if k in text} | {"model_type": "bart"}
    return Florence2Config(vision_config=vision, text_config=text, image_token_id=int(text["vocab_size"]), tie_word_embeddings=True)


_BLOCK = re.compile(r"^vision_tower\.blocks\.(\d+)\.(\d+)\.(spatial_block|channel_block)\.(.+)$")
_INNER = (("window_attn.norm.", "norm1."), ("channel_attn.norm.", "norm1."), ("window_attn.fn.", "window_attn."),
          ("channel_attn.fn.", "channel_attn."), ("ffn.norm.", "norm2."), ("ffn.fn.net.", "ffn."), ("conv1.fn.dw.", "conv1."),
          ("conv2.fn.dw.", "conv2."))


def native_name(key: str) -> list[str]:
    """The native state-dict names an original-layout tensor fills (a native name maps to itself; `[]` drops the tensor)."""
    if key.startswith("model.") or key == "lm_head.weight":
        return [key]
    if key == "language_model.final_logits_bias":
        return []
    if key == "language_model.model.shared.weight":
        base = "model.language_model"
        return [f"{base}.shared.weight", f"{base}.encoder.embed_tokens.weight", f"{base}.decoder.embed_tokens.weight", "lm_head.weight"]
    if key.startswith("language_model.model."):
        return ["model.language_model." + key[len("language_model.model."):]]
    proj = "model.multi_modal_projector."
    if key == "image_projection":
        return [proj + "image_projection.weight"]
    if key.startswith("image_proj_norm."):
        return [proj + key]
    if key.startswith("image_pos_embed."):
        return [proj + "image_position_embed." + key[len("image_pos_embed."):]]
    if key.startswith("visual_temporal_embed."):
        return [proj + key]
    if key.startswith("vision_tower.convs."):
        return ["model." + key.replace(".proj.", ".conv.")]
    if m := _BLOCK.match(key):
        rest = m.group(4)
        for old, new in _INNER:
            if rest.startswith(old):
                rest = new + rest[len(old):]
                break
        return [f"model.vision_tower.blocks.{m.group(1)}.{m.group(2)}.{m.group(3)}.{rest}"]
    raise KeyError(key)


def native_tensors(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, value in tensors.items():
        if key == "image_projection":
            value = value.t()  # a bare [in, out] parameter in the release, an nn.Linear here
        for name in native_name(key):
            out[name] = value
    return out


def model_class() -> type[nn.Module]:
    """The native class, whose `device` (where `generate` puts its tokens) is the one the model runs on: transformers looks at
    the first weight, which is on the CPU while the model is streamed."""
    from transformers import Florence2ForConditionalGeneration as Native

    return type(Native.__name__, (Native,), {"device": property(module_device), "__module__": Native.__module__})


def build_model(config_path: Path, tensors_of: Callable[[], dict[str, torch.Tensor]], dtype: torch.dtype) -> nn.Module:
    config = native_config(json.loads(config_path.read_text(encoding="utf-8")))
    with torch.device("meta"):
        model = model_class()(config)
    state = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in native_tensors(tensors_of()).items()}
    expected = model.state_dict()
    missing = sorted(set(expected) - set(state))
    extra = sorted(set(state) - set(expected))
    wrong = [k for k in expected if k in state and tuple(expected[k].shape) != tuple(state[k].shape)]
    if missing or extra or wrong:
        raise ValueError(f"not a Florence-2 file this config fits: {len(missing)} missing ({missing[:3]}), {len(extra)} unexpected "
                         f"({extra[:3]}), {len(wrong)} of the wrong shape ({wrong[:3]})")
    model.load_state_dict(state, strict=True, assign=True)
    model.requires_grad_(False)
    return model.eval()


# ---- the captioner ----


class Florence(nn.Module):
    def __init__(self, model: nn.Module, tokenizer: Any):
        super().__init__()
        self.model = model
        object.__setattr__(self, "tokenizer", tokenizer)

    @property
    def loc_base(self) -> int:
        return int(self.tokenizer.convert_tokens_to_ids(LOC_TOKENS[0]))

    def pixels(self, image: torch.Tensor) -> torch.Tensor:
        """`[H, W, 3]` float 0..1 -> `[1, 3, 768, 768]`."""
        x = image[..., :3].permute(2, 0, 1).unsqueeze(0).float()
        x = nn.functional.interpolate(x, size=(SIZE, SIZE), mode="bicubic", align_corners=False, antialias=True).clamp_(0, 1)
        mean = torch.tensor(MEAN).view(1, 3, 1, 1)
        std = torch.tensor(STD).view(1, 3, 1, 1)
        return (x - mean) / std

    def prompt(self, task: str, text: str, size: tuple[int, int]) -> str:
        template, kind = TASKS[task]
        if kind == "box":
            return template.format(input=box_tokens(text, size))
        if kind == "text":
            if not text.strip():
                raise ValueError(f"task {task} needs a text input")
            return template.format(input=text.strip())
        return template

    @torch.inference_mode()
    def run(self, image: torch.Tensor, task: str, text: str = "", *, max_new_tokens: int = 1024, num_beams: int = 3,
            cancel: Callable[[], None] | None = None) -> dict[str, Any]:
        """One picture `[H, W, 3]` (float 0..1) through one task: `{"text": ..., "boxes": [...], "labels": [...]}`."""
        if task not in TASKS:
            raise ValueError(f"unknown task {task!r}; the tasks are {', '.join(TASKS)}")
        height, width = int(image.shape[0]), int(image.shape[1])
        tok, model = self.tokenizer, self.model
        device = module_device(model)
        dtype = next(model.parameters()).dtype
        ids = tok(self.prompt(task, text, (width, height)), add_special_tokens=True, return_tensors="pt").input_ids.to(device)
        features = model.get_image_features(pixel_values=self.pixels(image).to(device, dtype)).pooler_output
        embeds = torch.cat([features, model.get_input_embeddings()(ids)], dim=1)
        mask = torch.ones(embeds.shape[:2], dtype=torch.long, device=device)
        if cancel:
            cancel()
        encoded = model.model.language_model.encoder(inputs_embeds=embeds, attention_mask=mask)
        out = model.generate(encoder_outputs=encoded, attention_mask=mask, max_new_tokens=int(max_new_tokens), num_beams=int(num_beams),
                             do_sample=False, early_stopping=False, no_repeat_ngram_size=3)
        return parse(tok, out[0].tolist(), task, (width, height), self.loc_base)


def box_tokens(text: str, size: tuple[int, int]) -> str:
    """`x1,y1,x2,y2` in pixels -> four location tokens."""
    try:
        x1, y1, x2, y2 = (float(v) for v in re.split(r"[\s,;]+", text.strip()) if v)
    except ValueError:
        raise ValueError("a region is four numbers: x1,y1,x2,y2 in pixels") from None
    w, h = size
    q = lambda v, n: min(BINS - 1, max(0, int(v / n * BINS)))  # noqa: E731
    return "".join(f"<loc_{q(v, n)}>" for v, n in ((x1, w), (y1, h), (x2, w), (y2, h)))


def parse(tok: Any, ids: list[int], task: str, size: tuple[int, int], loc_base: int) -> dict[str, Any]:
    """Generated ids -> text (and, for the location tasks, pixel boxes and labels)."""
    specials = {tok.bos_token_id, tok.eos_token_id, tok.pad_token_id}
    ids = [i for i in ids if i not in specials]
    w, h = size

    def decode(part: list[int]) -> str:
        return tok.decode(part, skip_special_tokens=False).replace("<s>", "").replace("</s>", "").replace("<pad>", "").strip()

    if task in TEXT_TASKS:
        return {"text": decode([i for i in ids if not loc_base <= i < loc_base + BINS]), "boxes": [], "labels": []}
    boxes: list[list[float]] = []
    labels: list[str] = []
    per = 8 if task in QUAD_TASKS else 4
    label: list[int] = []
    coords: list[int] = []
    for i in ids:
        if loc_base <= i < loc_base + BINS:
            coords.append(i - loc_base)
            if len(coords) == per:
                pts = [(c + 0.5) / BINS * (w if k % 2 == 0 else h) for k, c in enumerate(coords)]
                boxes.append([round(p, 1) for p in pts])
                labels.append(decode(label))
                label, coords = [], []
        elif coords:
            coords = []  # a partial box: drop it
            label = [i]
        else:
            label.append(i)
    lines = [f"{lab}: " + ",".join(f"{p:g}" for p in box) if lab else ",".join(f"{p:g}" for p in box) for box, lab in zip(boxes, labels)]
    return {"text": "\n".join(lines), "boxes": boxes, "labels": labels}


def load(path: Path, dtype: torch.dtype) -> Florence:
    """The captioner of `path`: a model.safetensors with config.json, tokenizer files and the rest of the release beside it, or in the folder
    `<file name>-config` beside it, as Graft downloads them."""
    from safetensors.torch import load_file
    from transformers import AutoTokenizer

    own = path.parent / f"{path.stem}-config"
    folder = own if own.is_dir() else path.parent
    config = folder / "config.json"
    if not config.is_file():
        raise FileNotFoundError(f"{config.name} is missing beside {path.name}: Florence-2 needs its config and tokenizer files")
    tok = AutoTokenizer.from_pretrained(str(folder))
    if tok.convert_tokens_to_ids(LOC_TOKENS[0]) in (None, tok.unk_token_id):
        tok.add_special_tokens({"additional_special_tokens": [*TASK_TOKENS, *LOC_TOKENS]})
    model = build_model(config, lambda: load_file(str(path)), dtype)
    return Florence(model, tok)
