"""Every value class through the transfer layer and back, in one process: a `Transfers` object exports
the value as chunk frames or a bundle file, a second one imports what the first sent, and the tensors
and metadata are compared. Shared memory is shown by the Rust transfer example against a real worker.

    python examples/transfer_codec_demo.py <scratch dir>
"""

import sys
from pathlib import Path

import torch

import leaxer as lx
from leaxer_worker import _protocol as p
from leaxer_worker.transfer import Transfers
from leaxer_worker.values import ValueStore


@lx.opaque("demo.points")
class Points:
    def __init__(self, xy: torch.Tensor, label: str) -> None:
        self.xy, self.label = xy, label

    def to_bundle(self):
        return {"xy": self.xy}, {"label": self.label}

    @classmethod
    def from_bundle(cls, tensors, meta):
        return cls(tensors["xy"], meta["label"])


def endpoint(name: str, scratch: Path, outbox: list):
    store = ValueStore()
    return store, Transfers(send=outbox.append, store=store, torch=torch, shm_prefix="demo", worker_id=name, temp_dir=str(scratch / "temp"))


def same(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.float(), b.float())
    if isinstance(a, lx.ImageValue) or isinstance(a, lx.MaskValue):
        return same(a.tensor, b.tensor)
    if isinstance(a, lx.LatentValue):
        return same(a.samples, b.samples) and a.arch == b.arch and a.batch_index == b.batch_index and (a.noise_mask is None) == (b.noise_mask is None)
    if isinstance(a, lx.ConditioningValue):
        return a.arch == b.arch and len(a.entries) == len(b.entries) and all(
            same(x.cross_attn, y.cross_attn) and (x.pooled is None) == (y.pooled is None) and set(x.extras) == set(y.extras) for x, y in zip(a.entries, b.entries))
    if isinstance(a, Points):
        return same(a.xy, b.xy) and a.label == b.label
    return False


def main(scratch: Path) -> None:
    g = torch.Generator().manual_seed(1)
    cases = {
        "Image": lx.ImageValue(torch.rand(2, 24, 32, 3, generator=g)),
        "Mask": lx.MaskValue(torch.rand(1, 24, 32, generator=g)),
        "Latent<sdxl> (+ noise mask, batch_index)": lx.LatentValue(torch.randn(2, 4, 8, 8, generator=g), "sdxl", torch.ones(2, 1, 8, 8), [3, 4]),
        "Latent<flux1.dev> bf16": lx.LatentValue(torch.randn(1, 16, 8, 8, generator=g).to(torch.bfloat16), "flux1.dev"),
        "Conditioning<sdxl> (pooled, tensor + JSON extras)": lx.ConditioningValue("sdxl", [
            lx.CondEntry(torch.randn(1, 77, 32, generator=g), torch.randn(1, 64, generator=g), {"time_ids": torch.arange(6.0), "strength": 0.5, "area": [1, 2]}),
            lx.CondEntry(torch.randn(1, 77, 32, generator=g)),
        ]),
        "Opaque<demo.points>": Points(torch.rand(5, 2, generator=g), "faces"),
        "Image fp8 (F8_E4M3) and an empty batch": lx.ImageValue(torch.rand(1, 4, 4, 3, generator=g).to(torch.float8_e4m3fn)),
        "Image of zero images": lx.ImageValue(torch.zeros(0, 8, 8, 3)),
    }
    types = {"Image": "Image", "Mask": "Mask", "Latent<sdxl> (+ noise mask, batch_index)": "Latent<sdxl>", "Latent<flux1.dev> bf16": "Latent<flux1.dev>",
             "Conditioning<sdxl> (pooled, tensor + JSON extras)": "Conditioning<sdxl>", "Opaque<demo.points>": "Opaque<demo.points>",
             "Image fp8 (F8_E4M3) and an empty batch": "Image", "Image of zero images": "Image"}
    for mode in ("chunked", "file"):
        print(f"== through {mode}")
        for label, value in cases.items():
            out_a, out_b = [], []
            sa, ta = endpoint("a", scratch, out_a)
            sb, tb = endpoint("b", scratch, out_b)
            vid = sa.put(value, types[label])
            ta.export(p.HostExport(req=7, value=vid, mode=mode))
            exported = next(m for m in out_a if isinstance(m, p.WorkerExported))
            for m in out_a:
                if isinstance(m, p.Chunk):
                    tb.chunk(m)
            r = exported.desc.repr
            size = r.bytes if mode == "chunked" else Path(r.path).stat().st_size
            tb.import_(p.HostImport(req=8, value=1 << 63 | 1, desc=exported.desc))
            back = sb.get(1 << 63 | 1)
            print(f"  {label:<52} bundle {size:>6} bytes in {sum(isinstance(m, p.Chunk) for m in out_a)} chunk frame(s); value meta {exported.desc.meta.to_wire()}; "
                  f"round trip {'EQUAL' if same(value, back) else 'DIFFERENT'}")
            ta.close()
            tb.close()
    print("== a model handle is refused (it is a descriptor, it moves without bytes)")
    out, (store, t) = [], (None, None)
    store = ValueStore()
    t = Transfers(send=out.append, store=store, torch=torch, shm_prefix="demo", worker_id="a", temp_dir=str(scratch / "temp"))
    vid = store.put(lx.ModelHandle(descriptor={"loader": "x.y"}, key="k", arch="sdxl"), "Model<sdxl>")
    try:
        t.export(p.HostExport(req=1, value=vid, mode="chunked"))
    except lx.Unsupported as e:
        print("  refused:", e)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
