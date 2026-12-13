"""Write a truly decoder-only copy of an SD-family VAE file (no `encoder.*`, no `quant_conv.*`).

    python -m graft_core_dev.tools.make_decoder_only_vae <vae.safetensors> --out <scratch>/vae-no-encoder.safetensors

Some community "decoder-only" VAEs still carry an encoder; when no file of the other kind is at hand,
this produces one so the loader's no-encoder path can be exercised. It never overwrites its input and
refuses an existing output unless --force is given. Write it to a scratch folder, never a model root.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from safetensors.torch import save_file

from graft_core.loading.state_dict import open_state_dict, read_header

_DROP = ("encoder.", "quant_conv.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("vae")
    ap.add_argument("--out", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    src, out = Path(args.vae).resolve(), Path(args.out).resolve()
    if src == out:
        raise SystemExit("refusing to overwrite the input file")
    if out.exists() and not args.force:
        raise SystemExit(f"{out.name} exists (use --force)")
    _, meta = read_header(src)
    state = open_state_dict(src)
    kept = {k: v.contiguous() for k, v in state.items() if not k.startswith(_DROP)}
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(kept, str(out), metadata={"graft.derived": "decoder-only copy (encoder and quant_conv removed)"})
    print(f"kept {len(kept)} of {len(state)} tensors ({len(state) - len(kept)} encoder-side tensors dropped); metadata keys dropped: {len(meta)}")


if __name__ == "__main__":
    main()
