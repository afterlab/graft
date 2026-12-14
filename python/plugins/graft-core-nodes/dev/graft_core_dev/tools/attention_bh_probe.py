"""Batch probe (X4): does PyTorch's fused sdpa fail when batch x heads exceeds 2^15? Runs one toy call per kernel variant on the
GPU and prints ok or the error; slicing in attention() is built only if a variant fails here.

    python -m graft_core_dev.tools.attention_bh_probe
"""

from __future__ import annotations

import torch

from graft_core.components import attention as A


def main() -> int:
    if not torch.cuda.is_available():
        print("no CUDA device")
        return 1
    print(f"torch {torch.__version__}")
    failed = 0
    for bh in (2**15, 2**15 + 1, 2**16 + 1):
        q = torch.randn(1, bh, 16, 64, device="cuda", dtype=torch.float16)
        for variant in (None, "sdpa_flash", "sdpa_efficient", "sdpa_math"):
            try:
                with A.using(variant):
                    out = A.attention(q, q, q)
                torch.cuda.synchronize()
                status = "ok" if bool(torch.isfinite(out).all()) else "non-finite"
            except Exception as err:  # noqa: BLE001
                status = f"FAIL {type(err).__name__}: {str(err).splitlines()[0][:100]}"
                failed += 1
            print(f"B*H={bh} {variant or 'default'}: {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
