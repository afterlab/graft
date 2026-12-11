"""Vendored model configs and tokenizers (see README.md and SOURCE.md in this folder).

Everything is addressed by a folder name relative to this package, so callers never build paths
themselves and nothing is fetched from a model hub.
"""

from __future__ import annotations

import copy
import json
from functools import cache
from pathlib import Path

CONFIG_ROOT = Path(__file__).resolve().parent

# CLIP token ids shared by CLIP-L and CLIP-G (same vocabulary).
CLIP_BOS = 49406
CLIP_EOS = 49407


def config_dir(*parts: str) -> Path:
    """Absolute path of a vendored folder, e.g. `config_dir("sdxl", "unet")`; raises if it is missing."""
    path = CONFIG_ROOT.joinpath(*parts)
    if not path.is_dir():
        raise FileNotFoundError(f"no vendored config folder {'/'.join(parts)!r}")
    return path


@cache
def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_config(*parts: str, name: str = "config.json") -> dict:
    """A copy of a vendored JSON config, e.g. `load_config("sdxl", "vae")`."""
    return copy.deepcopy(_read_json(config_dir(*parts) / name))


@cache
def clip_tokenizer():
    """The CLIP BPE tokenizer (vocabulary shared by CLIP-L and CLIP-G); special tokens are added by callers."""
    from transformers import CLIPTokenizer

    folder = config_dir("clip-l", "tokenizer")
    missing = [n for n in ("vocab.json", "merges.txt") if not (folder / n).is_file()]
    if missing:
        raise FileNotFoundError(
            f"CLIP BPE files {missing} are missing from configs/clip-l/tokenizer/ "
            "(the unmodified tokenizer/ files of the SDXL base repository; see configs/SOURCE.md)"
        )
    tok = CLIPTokenizer.from_pretrained(str(folder), local_files_only=True)
    # Guard against a tokenizer that silently maps everything to one id (wrong constructor, missing files).
    if tok("a photo", add_special_tokens=False)["input_ids"] != [320, 1125]:
        raise RuntimeError("vendored CLIP tokenizer does not reproduce the reference ids for 'a photo'")
    return tok
