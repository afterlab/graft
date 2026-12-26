"""The picture and the prompt as the release prepares them (README "Inference" and `UnlimitedSVGForCausalLM.infer` with
base_size = image_size = 2048, crop_mode off): transparent pixels flattened on white, the picture padded to a square of the network's size
on grey 127 (`ImageOps.pad`, bicubic, centred), normalised to -1..1; the prompt "<image> SVG:" in the plain template, a begin-of-sentence
token, the picture tokens in place of "<image>". The answer is the text up to the end-of-sentence token, stripped.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

PROMPT = "<image> SVG:"
IMAGE_TOKEN = "<image>"
GREY = (127, 127, 127)  # the normaliser's mean 0.5, as the release turns it into a colour (int(0.5 * 255))


def _bytes(x: torch.Tensor) -> np.ndarray:
    return (x.detach().float().cpu().clamp(0, 1) * 255).round().to(torch.uint8).numpy()


def picture(image: torch.Tensor, alpha: torch.Tensor | None, size: int) -> Image.Image:
    """`[H, W, C]` in 0..1 (and its alpha `[H, W]`, 1 = opaque) -> the padded `size` x `size` RGB picture."""
    rgb = Image.fromarray(_bytes(image[..., :3]), "RGB")
    if alpha is not None:
        if tuple(alpha.shape[-2:]) != tuple(image.shape[:2]):
            raise ValueError(f"the mask is {tuple(alpha.shape[-2:])} pixels, the picture {tuple(image.shape[:2])}")
        white = Image.new("RGB", rgb.size, (255, 255, 255))
        white.paste(rgb, mask=Image.fromarray(_bytes(alpha.reshape(alpha.shape[-2:])), "L"))
        rgb = white
    return ImageOps.pad(rgb, (size, size), method=Image.Resampling.BICUBIC, color=GREY)


def pixels(padded: Image.Image) -> torch.Tensor:
    """The padded picture -> `[1, 3, S, S]` in -1..1 (ToTensor, then Normalize with mean and std 0.5), rounded to bf16 as the release
    hands it to the network."""
    x = torch.from_numpy(np.asarray(padded, dtype=np.uint8).copy()).permute(2, 0, 1).float().div(255)
    return ((x - 0.5) / 0.5)[None].to(torch.bfloat16)


def prompt_ids(tok: Any, bos: int, image_token: int, tokens: int) -> tuple[list[int], list[int]]:
    """Token ids of the prompt and the positions of its picture tokens."""
    before, after = PROMPT.split(IMAGE_TOKEN)
    head = [bos, *tok.encode(before)]
    ids = [*head, *([image_token] * tokens), *tok.encode(after)]
    return ids, list(range(len(head), len(head) + tokens))


def answer(tok: Any, ids: list[int]) -> str:
    """The generated ids as the release decodes them: special tokens kept, the end token (never in `ids` here) cut, stripped."""
    return tok.decode(ids, skip_special_tokens=False).strip()
