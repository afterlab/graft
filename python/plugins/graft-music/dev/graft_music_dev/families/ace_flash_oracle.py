"""Tiny differential of the ACE Music V1 Flash port against the official code (ACE-Music/ACE-Music-V1-Flash,
Apache-2.0) and compressed-tensors 0.17 (Apache-2.0), on CPU in float32.

Run offline in the oracle venv (torch, transformers, safetensors, numpy, pyyaml; loguru is stubbed):

    python -I ace_flash_oracle.py --upstream <ACE-Music-V1-Flash checkout> --ct <compressed_tensors package dir> --repo <graft checkout>

The harness's tiny files (`ace_flash.py` beside this file) are loaded by Graft's loaders and by the official PyTorch
backend, then compared: the looped language model's logits over a prefill and five cached decode steps at loop depths
1, 2 and 3, the window repetition penalty and the top-k/top-p cut; the caption and lyrics encoders; DiT windows (a
first window and a continuation with a locked overlap and redo blend) with the midpoint, euler and ab3 samplers and the
official Threefry noise; the audio decoder's chunked decode from a sample offset; the streaming timeline; the int4,
int8 and mxfp8 layouts against compressed-tensors' own unpacking. Exit status 1 on any mismatch beyond the tolerance.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import types
from pathlib import Path

TOL = 2e-4


def _stub_loguru() -> None:
    class _Log:
        def __getattr__(self, name):
            return lambda *a, **k: self if name in ("bind", "opt") else None

    mod = types.ModuleType("loguru")
    mod.logger = _Log()
    sys.modules["loguru"] = mod


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, type=Path)
    ap.add_argument("--ct", required=True, type=Path, help="the compressed_tensors package folder (only helpers.py is executed)")
    ap.add_argument("--repo", required=True, type=Path)
    args = ap.parse_args()
    os.environ["ACEMUSIC_COMPILE"] = "0"
    _stub_loguru()
    sys.path[:0] = [str(args.upstream), str(args.repo / "python/plugins/graft-music/src"), str(args.repo / "python/plugins/graft-music/dev"),
                    str(args.repo / "python/plugins/graft-core-nodes/src"), str(args.repo / "python/plugins/graft-core-nodes/dev"),
                    str(args.repo / "python/graft-sdk/src")]
    import numpy as np
    import torch

    torch.manual_seed(0)
    problems: list[str] = []

    def cmp(name, a, b, tol=TOL):
        a, b = torch.as_tensor(a).float(), torch.as_tensor(b).float()
        if a.shape != b.shape:
            problems.append(f"{name}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
            print(f"{name}: SHAPE {tuple(a.shape)} vs {tuple(b.shape)}")
            return
        if not a.numel():
            print(f"{name}: empty on both sides ok")
            return
        err = float((a - b).abs().max() / b.abs().max().clamp(min=1e-6))
        print(f"{name}: max rel err {err:.2e} {'ok' if err <= tol else 'MISMATCH'}")
        if err > tol:
            problems.append(f"{name}: {err:.2e}")

    from graft_music_dev.families import ace_flash as H
    from graft_music.ace_flash import contract as C, lm as L, loader, quant, timeline as TL

    work = Path(tempfile.mkdtemp(prefix="ace-flash-oracle-"))
    files = H.write(work, 0, args.repo)

    # ---------------------------------------------------------------- language model
    import acemusic.backend.pytorch.lm_transformers as up_lm

    tok = loader.tokenizer(files["lm"] / "tokenizer.json")
    prompt = C.chat_for("synth pop", "[Verse]\nla la", True)[1] + "<think>\nbpm: 120\n"
    ids = tok.encode(prompt, add_special_tokens=False).ids
    for depth in (1, 2, 3):
        os.environ["ACEMUSIC_LOOP_DEPTH"] = str(depth)
        ref, ref_cfg = up_lm.load_looped_model(files["lm"], device="cpu", dtype=torch.float32)
        mine = loader.load_lm({"path": str(files["lm"]), "dtype": "fp32", "depth": depth})
        from transformers import DynamicCache

        rc, mc = DynamicCache(config=ref_cfg), DynamicCache(config=mine.cfg)
        kw = up_lm.cache_keyword(ref.forward)
        steps = [ids] + [[int(t)] for t in tok.encode("A minor 4", add_special_tokens=False).ids[:5]]
        for i, chunk in enumerate(steps):
            x = torch.tensor([chunk])
            with torch.no_grad():
                a = ref(input_ids=x, **{kw: rc}, use_cache=True, logits_to_keep=1).logits[0, -1]
                h = mine.model.model(input_ids=x, cache=mc, use_cache=True).last_hidden_state[0, -1]
                b = mine.model.model.embed_tokens.weight @ h
            cmp(f"lm depth {depth} logits step {i}", b, a)
    os.environ["ACEMUSIC_LOOP_DEPTH"] = "2"
    logits = torch.randn(300)
    hist = [int(t) for t in torch.randint(0, 300, (80,))]
    cmp("penalty", L.penalize(logits, hist, lambda t: t, 1.2, 50), up_lm.penalize(logits, hist, 1.2, 50))
    probs = torch.softmax(torch.randn(300) * 3, -1)
    for top_k, top_p in ((30, 0.9), (100, 0.95), (0, 0.5), (5, 1.0)):
        ref_p = up_lm.truncate(probs, top_p=top_p, top_k=top_k)
        size = probs.numel()
        limit = min(top_k, size) if top_k > 0 else size
        values, idx = torch.sort(probs, descending=True, stable=True)
        values, idx = values[:limit], idx[:limit]
        if top_p < 1.0:
            before = torch.cumsum(values, 0) - values
            keep = before < top_p
            keep[0] = True
            values = values * keep
        mine_p = torch.zeros(size)
        mine_p[idx] = values / values.sum()
        cmp(f"top-k {top_k} top-p {top_p}", mine_p, ref_p, 1e-6)

    # ---------------------------------------------------------------- quantised layouts vs compressed-tensors
    helpers = {}
    exec(compile((args.ct / "compressors/pack_quantized/helpers.py").read_text(), "ct_helpers", "exec"), helpers)
    for bits in (4, 8):
        vals = torch.randint(-(1 << (bits - 1)), 1 << (bits - 1), (48, 96), dtype=torch.int8)
        packed = helpers["pack_to_int32"](vals, bits)
        cmp(f"int{bits} unpack (ct pack)", quant.unpack_int32(packed, bits, 96, 1), vals, 0)
        cmp(f"int{bits} pack (ct unpack)", helpers["unpack_from_int32"](quant.pack_int32(vals, bits), bits, vals.shape), vals, 0)
        zp = torch.randint(-(1 << (bits - 1)), 1 << (bits - 1), (48, 3), dtype=torch.int8)
        zpp = helpers["pack_to_int32"](zp, bits, packed_dim=0)
        cmp(f"int{bits} zero points (packed rows)", quant.unpack_int32(zpp, bits, 48, 0), zp, 0)
        scale = torch.rand(48, 3) * 0.1
        spec = quant.QuantSpec("ct_pack_int", group_size=32, bits=bits)
        comps = {"weight_packed": packed, "weight_scale": scale.to(torch.bfloat16), "weight_shape": torch.tensor([48, 96])}
        if bits == 4:
            comps["weight_zero_point"] = zpp
        w = quant.PackedIntWeight(spec, (48, 96), comps)
        w.configure({"num_bits": bits, "group_size": 32})
        s = scale.to(torch.bfloat16).float().repeat_interleave(32, 1)
        want = (vals.float() - (zp.float().repeat_interleave(32, 1) if bits == 4 else 0)) * s
        cmp(f"int{bits} dense", w.dense(torch.float32), want, 1e-6)
    from graft_core.components.quant.formats.mx import Mxfp8Weight, swizzle

    for rows in (16, 256):
        q = (torch.randn(rows, 128) * 50).clamp(-448, 448).to(torch.float8_e4m3fn)
        e = torch.randint(110, 135, (rows, 4), dtype=torch.uint8)
        ref_w = q.float().reshape(rows, 4, 32) * (2.0 ** (e.to(torch.int32) - 127).to(torch.bfloat16)).float()[..., None]
        state = quant.build_layers({"x.weight": q, "x.weight_scale": e}, {"quantization_config": {
            "quant_method": "compressed-tensors", "config_groups": {"g": {"format": "mxfp8-quantized", "weights": {"num_bits": 8}}}}})
        cmp(f"mxfp8 dense ({rows} rows)", state["x.weight"].dense(torch.float32), ref_w.reshape(rows, 128), 1e-6)
    del Mxfp8Weight, swizzle

    # ---------------------------------------------------------------- DiT
    from acemusic.backend.pytorch import dit as up_dit

    class _Tok:
        def __init__(self, t):
            self.t = t

        def __call__(self, text, add_special_tokens=False, truncation=True, max_length=None, return_tensors="pt"):
            ids = self.t.encode(text, add_special_tokens=False).ids[:max_length]
            return types.SimpleNamespace(input_ids=torch.tensor([ids]))

    mine_dit = loader.load_dit({"path": str(files["dit"]), "dtype": "fp32"})
    ref_dit = _official_dit(up_dit, files["dit"], _Tok(mine_dit.tokenizer))
    cond = {"caption": "synth pop", "lyrics": "[Verse]\nla la", "duration_seconds": 12.0, "bpm": 120, "timesignature": "4",
            "keyscale": "A minor", "vocal_language": "en", "caption_source": "cot"}
    with torch.no_grad():
        (rp, rl), _ = ref_dit._conditions(cond)
        mp_, ml = mine_dit.conditions(cond, "en")
    cmp("caption encoder", mp_, rp)
    cmp("lyrics encoder", ml, rl)
    music = [int(t) for t in torch.randint(0, 32768, (300,))]
    first_ref = None
    for sampler in ("midpoint", "euler", "ab3"):
        a, _ = ref_dit.generate(music[:256], cond, torch.empty(0, 128), seed=7, redo=0, steps=2, sampler=sampler)
        b = mine_dit.generate(music[:256], cond, torch.empty(0, 128), seed=7, redo=0, steps=2, sampler=sampler)
        cmp(f"DiT first window ({sampler})", b, a)
        first_ref = a if first_ref is None else first_ref
        a2, _ = ref_dit.generate(music[:300], cond, first_ref[:256], seed=7, redo=16, steps=2, sampler=sampler)
        b2 = mine_dit.generate(music[:300], cond, first_ref[:256], seed=7, redo=16, steps=2, sampler=sampler)
        cmp(f"DiT continuation window ({sampler})", b2, a2)
    a3, _ = ref_dit.generate(music[:299], cond, torch.empty(0, 128), seed=9, steps=1, sampler="euler", full_context=True)
    b3 = mine_dit.generate(music[:299], cond, torch.empty(0, 128), seed=9, steps=1, sampler="euler", full_context=True)
    cmp("DiT whole song (odd length)", b3, a3)

    # ---------------------------------------------------------------- decoder
    from acemusic.backend.pytorch.audio_decoder import AceMusicFlashAudioDecoder

    ref_dec = AceMusicFlashAudioDecoder(files["decoder"].parent, "cpu")
    mine_dec = loader.load_decoder({"path": str(files["decoder"]), "dtype": "fp32"})
    lat = torch.randn(300, 128) * 0.5
    for start in (0, 1920 * 100 + 7):
        cmp(f"decoder from sample {start}", mine_dec.decode(lat, start_sample=start), ref_dec.decode(lat, start_sample=start))

    # ---------------------------------------------------------------- timeline
    from acemusic import timeline as up_tl

    rt, mt = up_tl.Timeline(16), TL.Timeline(16)
    available = 0
    gen = torch.Generator().manual_seed(3)
    for step, closed in ((256, False), (768, False), (1280, False), (1400, True), (1400, True)):
        available = step
        rw, mw = rt.next_window(available, closed), mt.next_window(available, closed)
        if (rw is None) != (mw is None) or (rw and (rw.start, rw.end, rw.overlap, rw.redo, rw.final) != (mw.start, mw.end, mw.overlap, mw.redo, mw.final)):
            problems.append(f"timeline window at {step}: {rw} vs {mw}")
            continue
        if rw is None:
            continue
        latent = torch.randn(rw.end - rw.start, 128, generator=gen)
        latent[: rw.locked] = torch.as_tensor(rt.reference(rw)[: rw.locked])
        start = rt.committed - rw.start * TL.SAMPLES_PER_FRAME
        pcm = torch.randn((rw.end - rw.start) * TL.SAMPLES_PER_FRAME - start, 2, generator=gen)
        ra = rt.accept(rw, latent.numpy(), pcm.numpy(), pcm_start=start, codec_tail=0)
        ma = mt.accept(mw, latent, pcm, pcm_start=start)
        if ra[0] != ma[0]:
            problems.append(f"timeline begin {ra[0]} vs {ma[0]}")
        cmp(f"timeline window {rw.start}-{rw.end} stable audio", ma[1], torch.from_numpy(np.asarray(ra[1])), 1e-6)
    cmp("timeline tail", mt.finish()[1], torch.from_numpy(np.asarray(rt.finish()[1])), 1e-6)

    print("\nPASS" if not problems else "\nFAIL:\n  " + "\n  ".join(problems))
    return 1 if problems else 0


def _official_dit(up, folder: Path, tokenizer):
    """The official AceMusicFlashDiT on the tiny folder, built the way its constructor builds it (no AutoTokenizer)."""
    import json
    from collections import OrderedDict

    import torch
    from safetensors.torch import load_file
    from torch import nn

    from acemusic.backend.pytorch import dit_tower

    def refiner(layers, state, bidirectional):
        """The official binding without its release-size check (16 x 2048 bf16 rows): the tiny rows are 16 x 32."""
        names = ("refiner_key", "refiner_value", "refiner_scale")
        if not any(k.rsplit(".", 1)[-1] in names for k in state):
            return False
        for i in range(18, 24):
            for n in names:
                layers[i].register_buffer(n, state[f"layers.{i}.{n}"])
        return True

    dit_tower._load_refiner_buffers = refiner
    self = up.AceMusicFlashDiT.__new__(up.AceMusicFlashDiT)
    self.device = torch.device("cpu")
    config = json.loads((folder / "config.json").read_text())
    self.settings = config["sampler"]
    self.patch = 1
    self.tokenizer = tokenizer
    self.shared = self.low_vram = self.park_encoders = False
    kernels = up.load_kernels(self.device)
    self.gdn_backend = self.conv_backend = "torch"
    self.text_cache = {"prompt": OrderedDict(), "lyric": OrderedDict()}
    self._residents = {}
    tensors = {k: v.float() for k, v in load_file(str(folder / "weights.safetensors")).items()}

    def tower(prefix, norm, spec, bidirectional):
        state = {k.removeprefix(prefix): tensors.pop(k) for k in tuple(tensors) if k.startswith(prefix)}
        return up.Tower(spec, state, tensors.pop(norm), self.device, bidirectional=bidirectional, kernels=kernels)

    self.encoders = {}
    for name, prefix in (("prompt", "prompt_encoder"), ("lyric", "lyrics_encoder")):
        t = tower(f"{prefix}.transformer.", f"{prefix}.norm.weight", config["text_tower"], False)
        self.encoders[name] = (nn.Embedding.from_pretrained(tensors.pop(f"{prefix}.embed_tokens.weight")), t)
    backbone = tower("model.transformer.", "model.final_norm.weight", config["tower"], True)
    for key in ("prompt_null_emb", "lyrics_null_emb"):
        tensors.pop(key)
    self.silence = tensors.pop("silence_latents")[0]
    state = {k.removeprefix("model."): v for k, v in tensors.items()}
    with torch.device("meta"):
        model = up.FlowText2Music(config["tower"]["hidden_size"], config["text_tower"]["hidden_size"], state)
    model.load_state_dict(state, strict=True, assign=True)
    model.transformer = backbone
    self.model = model.eval().requires_grad_(False)
    self.forward = self.model
    return self


if __name__ == "__main__":
    sys.exit(main())
