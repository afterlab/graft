"""Write the toy denoiser's weight files (no download, no training: fixed, seeded weights).

    python tools/make_weights.py <models-dir>/toy

writes, into that folder:
    toy-denoiser.safetensors       bf16 weights
    toy-denoiser-fp8.safetensors   the same weights stored as fp8 e4m3fn (half the size)
    toy-denoiser-Q8_0.gguf         GGUF: Q8_0 blocks for the linear weights whose rows are a multiple of 32,
                                   F32 for the rest (the usual GGUF split)
    toy-palette-lora.safetensors   a rank-4 LoRA on mix.out that moves the palette from warm to cool

Run it with any Python that has torch, safetensors, gguf and numpy (the plugin's environment has them).
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HIDDEN, KERNEL, RANK = 64, 5, 4
WARM = [[1.0, 0.35, -0.15], [0.25, 0.75, 0.0], [-0.25, 0.15, 0.55]]
COOL = [[0.45, 0.0, 0.25], [0.1, 0.8, 0.35], [0.3, 0.25, 1.1]]


def palette(c: torch.Tensor, p: list[list[float]], gain: float = 2.6) -> torch.Tensor:
    return 0.5 + 0.5 * torch.tanh(gain * ((c - 0.5) @ torch.tensor(p).T))


def weights() -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    g = torch.Generator().manual_seed(7)
    r = torch.arange(KERNEL) - KERNEL // 2
    k1 = torch.exp(-(r.float() ** 2) / (2 * 1.2 ** 2))
    k2 = torch.outer(k1, k1)
    smooth = (k2 / k2.sum()).expand(3, 1, KERNEL, KERNEL).contiguous()
    w_in, b_in = torch.randn(HIDDEN, 3, generator=g) * 2.0, torch.randn(HIDDEN, generator=g) * 0.5
    w_mid, b_mid = torch.randn(HIDDEN, HIDDEN, generator=g) * 1.5 / math.sqrt(HIDDEN), torch.randn(HIDDEN, generator=g) * 0.1
    colours = torch.rand(40000, 3, generator=g) * 1.5 - 0.25
    feats = F.silu(F.silu(colours @ w_in.T + b_in) @ w_mid.T + b_mid)
    ones = torch.ones(len(colours), 1)
    sol = torch.linalg.lstsq(torch.cat([feats, ones], 1), palette(colours, WARM)).solution  # [HIDDEN + 1, 3]
    w_out, b_out = sol[:-1].T.contiguous(), sol[-1].contiguous()
    # The LoRA cannot move the bias: fit the cool palette's weight with the bias fixed, keep the top RANK directions.
    w_cool = torch.linalg.lstsq(feats, palette(colours, COOL) - b_out).solution.T
    u, s, vh = torch.linalg.svd(w_cool - w_out, full_matrices=False)
    up, down = (u[:, :RANK] * s[:RANK].sqrt()).contiguous(), (s[:RANK].sqrt()[:, None] * vh[:RANK]).contiguous()
    base = {"smooth.weight": smooth, "mix.in.weight": w_in, "mix.in.bias": b_in, "mix.mid.weight": w_mid,
            "mix.mid.bias": b_mid, "mix.out.weight": w_out, "mix.out.bias": b_out}
    lora = {"mix.out.lora_down.weight": down, "mix.out.lora_up.weight": up, "mix.out.alpha": torch.tensor(float(RANK))}
    return base, lora


def write_gguf(path: Path, base: dict[str, torch.Tensor]) -> None:
    import gguf

    w = gguf.GGUFWriter(str(path), arch="toydiff")
    w.add_name("toy denoiser")
    w.add_file_type(gguf.LlamaFileType.MOSTLY_Q8_0)
    for name, t in base.items():
        arr = t.float().numpy()
        if name.endswith(".weight") and arr.ndim == 2 and arr.shape[1] % 32 == 0:
            q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
            w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main(out: Path) -> None:
    from safetensors.torch import save_file

    out.mkdir(parents=True, exist_ok=True)
    base, lora = weights()
    meta = {"arch": "toydiff", "note": "example weights from examples/plugins/toy-diffusion/tools/make_weights.py"}
    save_file({k: v.to(torch.bfloat16) for k, v in base.items()}, str(out / "toy-denoiser.safetensors"), metadata=meta)
    save_file({k: v.to(torch.float8_e4m3fn) if k.startswith("mix.") and k.endswith("weight") else v.to(torch.bfloat16)
               for k, v in base.items()}, str(out / "toy-denoiser-fp8.safetensors"), metadata=meta)
    write_gguf(out / "toy-denoiser-Q8_0.gguf", base)
    save_file({k: v.float() for k, v in lora.items()}, str(out / "toy-palette-lora.safetensors"), metadata=meta)
    for f in sorted(out.iterdir()):
        print(f"{f.name}\t{f.stat().st_size} bytes")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(Path(sys.argv[1]))
