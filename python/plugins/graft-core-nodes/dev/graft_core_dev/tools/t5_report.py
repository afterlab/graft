"""T5-XXL variants against the fp16 encoder: load report, then encoder outputs compared on the same prompts.

    python -m graft_core_dev.tools.t5_report --fp16 <t5 fp16> [--fp8 <t5 fp8>] [--gguf <t5 gguf>] [--length 512]

For every file: storage format, linear kinds, bytes held, and for GGUF the key-map report (tensors
mapped, GGUF tensors without a target, ignored tensors, encoder parameters left unfilled; both counts
must be 0 or loading fails). Then each prompt is encoded by every variant and compared with the fp16
encoder computed in bf16 (the normal setting) and with the fp16 weights computed in fp32 (the most
precise local reference): cosine similarity over the whole output, the lowest per-token cosine over the
prompt's real tokens (with that token's position and text), and the max abs difference next to the
reference's max abs value. Each (prompt, length) job is labelled by its prompt number and padded
length. Run it under the GPU lock.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import torch

from graft_core.flux.t5 import load_t5
from graft_core.configs import t5_tokenizer
from graft_core.flux.text import t5_hidden, t5_ids
from graft_core_dev.tools.helpers import weight_bytes

PROMPTS = (
    "a red fox sitting in fresh snow at dawn, soft golden light, detailed fur, photograph",
    'a neon sign that says "GRAFT" on a wet brick wall at night, reflections, cinematic',
)


def encode_variant(label: str, path: Path, compute: torch.dtype, jobs: list[tuple[str, int]], *, device: str = "cuda"):
    """Load one T5 file, print its report, encode every (prompt, length); returns `{job: (hidden, tokens)}`."""
    start = time.perf_counter()
    model, info = load_t5(path, device=device, compute_dtype=compute)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - start
    keys = info.keys
    print(f"[{label}] storage {info.storage}, compute {str(compute).removeprefix('torch.')}, "
          f"{weight_bytes(model) / 2**30:.2f} GiB held, loaded in {seconds:.1f} s")
    print(f"    {info.quant.summary()}")
    print(f"    key map: {keys.mapped} tensors mapped, {len(keys.without_target)} without a target, "
          f"{len(keys.ignored)} ignored, {len(keys.unfilled)} encoder parameters unfilled")
    if keys.ignored:
        print(f"    ignored: {keys.ignored[:6]}{' ...' if len(keys.ignored) > 6 else ''}")
    out = {job: t5_hidden(model, job[0], job[1]) for job in jobs}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out


def compare(a: torch.Tensor, ref: torch.Tensor, pieces: list[str]) -> str:
    """Whole-output cosine, the lowest cosine over the real tokens `pieces` (and where), max abs diff."""
    a, ref = a.double()[0], ref.double()[0]
    tokens = len(pieces)
    cos = torch.nn.functional.cosine_similarity(a.flatten(), ref.flatten(), dim=0)
    per_token = torch.nn.functional.cosine_similarity(a[:tokens], ref[:tokens], dim=-1)
    worst = int(per_token.argmin())
    diff = (a - ref).abs().max()
    return (f"cosine {float(cos):.6f}, min token cosine {float(per_token[worst]):.6f} "
            f"(token {worst} {pieces[worst]!r}), "
            f"max abs diff {float(diff):.4g} (reference max abs {float(ref.abs().max()):.4g})")


def report(files: dict[str, Path], jobs: list[tuple[str, int]]) -> dict[str, dict]:
    """Encode every (prompt, length) job with every file and print the comparisons.

    `files` needs `fp16`, optionally `fp8` and `gguf`. Returns `{label: {job: (hidden, tokens)}}` with
    labels `fp16 (fp32 compute)`, `fp16`, `fp8`, `gguf`.
    """
    runs = {"fp16 (fp32 compute)": (files["fp16"], torch.float32), "fp16": (files["fp16"], torch.bfloat16)}
    for name in ("fp8", "gguf"):
        if files.get(name):
            runs[name] = (files[name], torch.bfloat16)
    results = {label: encode_variant(label, path, dtype, jobs) for label, (path, dtype) in runs.items()}
    prompts = list(dict.fromkeys(prompt for prompt, _ in jobs))
    for job in jobs:
        prompt, length = job
        ids, tokens = t5_ids(prompt, length)
        pieces = t5_tokenizer().convert_ids_to_tokens(ids[0, :tokens].tolist())
        print(f"prompt {prompts.index(prompt) + 1}, length {length} ({tokens} tokens incl. </s>): {prompt[:60]}")
        for label in results:
            if label.startswith("fp16 (fp32"):
                continue
            for ref in ("fp16", "fp16 (fp32 compute)"):
                if ref == label:
                    continue
                print(f"    {label:>5} vs {ref:<20} {compare(results[label][job][0], results[ref][job][0], pieces)}")
    return results


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--fp16", type=Path, required=True)
    ap.add_argument("--fp8", type=Path)
    ap.add_argument("--gguf", type=Path)
    ap.add_argument("--length", type=int, default=512)
    args = ap.parse_args(argv)
    report({"fp16": args.fp16, "fp8": args.fp8, "gguf": args.gguf}, [(p, args.length) for p in PROMPTS])
    return 0


if __name__ == "__main__":
    sys.exit(main())
