"""Tiny differential of the ACE-Step 1.5 port against the official code (ACE-Step-1.5, MIT), on CPU in float32.

Run offline in the oracle venv (torch, transformers, vector-quantize-pytorch 1.27, einops, loguru, pytorch-wavelets):

    python -I ace_step_oracle.py --upstream <ACE-Step-1.5 checkout> --repo <graft checkout>

One random tiny config (GQA, sliding and full layers, an encoder narrower than the decoder as in the XL files) is
built with the official `AceStepConditionGenerationModel`, its weights loaded into Graft's `AceStep` (strict), and
compared: the condition encoder, one DiT forward, the FSQ tokenizer (codes and quantized values) and detokenizer, the
codes -> hints path, then whole `generate_audio` runs from the same seed: turbo text2music (8 steps, shift 3, DCW),
turbo repaint (injection and boundary blend), turbo cover at strength 0.5 (the non-cover switch) and Heun, and the
base model with APG, ADG and an SDE-free CFG interval. Exit status 1 on any mismatch beyond the tolerance.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

TOL = 2e-4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--upstream", required=True, type=Path)
    ap.add_argument("--repo", required=True, type=Path)
    args = ap.parse_args()
    sys.path[:0] = [str(args.upstream), str(args.repo / "python/plugins/graft-music/src"),
                    str(args.repo / "python/plugins/graft-core-nodes/src"), str(args.repo / "python/graft-sdk/src")]
    import torch

    from acestep.models.base.modeling_acestep_v15_base import AceStepConditionGenerationModel as Base
    from acestep.models.turbo.configuration_acestep_v15 import AceStepConfig
    from acestep.models.turbo.modeling_acestep_v15_turbo import AceStepConditionGenerationModel as Turbo
    from graft_music.ace_step import pipeline as P
    from graft_music.ace_step.loader import config_from_shapes
    from graft_music.ace_step.model import AceStep

    torch.manual_seed(0)
    tiny = dict(hidden_size=96, intermediate_size=160, num_hidden_layers=4, num_attention_heads=6, num_key_value_heads=2, head_dim=16,
                text_hidden_dim=40, num_lyric_encoder_hidden_layers=2, num_timbre_encoder_hidden_layers=2,
                num_attention_pooler_hidden_layers=2, fsq_dim=64, sliding_window=8, vocab_size=64003,
                encoder_hidden_size=64, encoder_intermediate_size=128, encoder_num_attention_heads=4, encoder_num_key_value_heads=2)
    cfg = AceStepConfig(**{k: v for k, v in tiny.items() if not k.startswith("encoder_")})
    for k, v in tiny.items():
        if k.startswith("encoder_"):
            setattr(cfg, k, v)
    cfg._attn_implementation = "sdpa"
    problems: list[str] = []

    def cmp(name, a, b, tol=TOL):
        a, b = a.float(), b.float()
        if a.shape != b.shape:
            problems.append(f"{name}: shape {tuple(a.shape)} vs {tuple(b.shape)}")
            print(f"{name}: SHAPE {tuple(a.shape)} vs {tuple(b.shape)}")
            return
        err = float((a - b).abs().max() / b.abs().max().clamp(min=1e-6))
        print(f"{name}: max rel err {err:.2e} {'ok' if err <= tol else 'MISMATCH'}")
        if err > tol:
            problems.append(f"{name}: {err:.2e}")

    for kind, cls in (("turbo", Turbo), ("base", Base)):
        ref = cls(cfg).eval()
        gen = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for _, p in ref.named_parameters():
                p.add_(torch.randn(p.shape, generator=gen) * 0.05)
        state = ref.state_dict()
        mcfg = config_from_shapes({k: tuple(v.shape) for k, v in state.items()})
        mcfg.sliding_window = tiny["sliding_window"]  # not in the shapes; the published files use 128, the loader's default
        mine = AceStep(mcfg).eval()
        mine.load_state_dict(state, strict=True)
        B, T = 2, 60
        g2 = torch.Generator().manual_seed(2)
        text, lyric = torch.randn(B, 11, 40, generator=g2), torch.randn(B, 17, 40, generator=g2)
        tmask = torch.ones(B, 11, dtype=torch.long)
        tmask[1, 8:] = 0
        lmask = torch.ones(B, 17, dtype=torch.long)
        lmask[0, 12:] = 0
        refer = torch.randn(3, 40, 64, generator=g2)
        order = torch.tensor([0, 1, 1])
        silence = torch.randn(1, 200, 64, generator=g2) * 0.3
        src = torch.randn(B, T, 64, generator=g2)
        chunk = torch.ones(B, T)
        with torch.no_grad():
            e1, m1 = ref.encoder(text_hidden_states=text, text_attention_mask=tmask, lyric_hidden_states=lyric, lyric_attention_mask=lmask,
                                 refer_audio_acoustic_hidden_states_packed=refer, refer_audio_order_mask=order)
            e2, m2 = mine.encoder(text, tmask, lyric, lmask, refer, order)
            cmp(f"{kind} lyric encoder", mine.encoder.lyric_encoder(lyric, lmask),
                ref.encoder.lyric_encoder(inputs_embeds=lyric, attention_mask=lmask).last_hidden_state)
            cmp(f"{kind} timbre encoder", mine.encoder.timbre_encoder(refer, order)[0], ref.encoder.timbre_encoder(refer, order)[0])
            cmp(f"{kind} condition encoder", e2, e1)
            if not torch.equal(m1.bool(), m2.bool()):
                problems.append(f"{kind} condition mask differs")
            q1, i1, _ = ref.tokenize(src, silence, torch.ones(B, T))
            q2, i2 = mine.tokenize(src, silence)
            cmp(f"{kind} FSQ quantized", q2, q1)
            if not torch.equal(i1.long().flatten(), i2.long().flatten()):
                problems.append(f"{kind} FSQ codes differ")
            cmp(f"{kind} detokenizer", mine.detokenizer(q2), ref.detokenize(q1))
            cmp(f"{kind} codes -> hints", mine.hints_from_codes(i2.flatten(1))[:, :T],
                ref.detokenize(ref.tokenizer.quantizer.get_output_from_indices(i1))[:, :T])
            ctx = torch.cat([src, chunk.unsqueeze(-1).repeat(1, 1, 64)], -1)
            x = torch.randn(B, T, 64, generator=g2)
            t = torch.tensor([0.7, 0.3])
            v1 = ref.decoder(hidden_states=x, timestep=t, timestep_r=t, attention_mask=torch.ones(B, T), encoder_hidden_states=e1,
                             encoder_attention_mask=m1, context_latents=ctx, use_cache=False)[0]
            v2 = mine.decoder(x, t, ctx, mine.decoder.cross_kv(e1))
            cmp(f"{kind} DiT forward", v2, v1)

        def run(task, **kw):
            mask = kw.pop("repaint", None)
            cover = kw.pop("cover", False)
            strength = kw.get("cover_strength", 1.0)
            rm = None
            chunk_ = torch.ones(B, T)
            if mask is not None:
                chunk_ = torch.zeros(B, T)
                chunk_[:, mask[0]:mask[1]] = 1
                rm = chunk_.bool()
            srcl = src.clone()
            if rm is not None:
                srcl[:, mask[0]:mask[1]] = silence[0, mask[0]:mask[1]]
            iscover = torch.tensor([cover] * B)
            nct, ncm = (text.flip(1), tmask) if strength < 1.0 else (None, None)
            req = P.Request(task=task, seed=7, **kw)
            turbo = kind == "turbo"
            inj, cf, _ = P.repaint_config(req.repaint_mode, req.repaint_strength)
            up = dict(text_hidden_states=text, text_attention_mask=tmask, lyric_hidden_states=lyric, lyric_attention_mask=lmask,
                      refer_audio_acoustic_hidden_states_packed=refer, refer_audio_order_mask=order, src_latents=srcl,
                      chunk_masks=chunk_.unsqueeze(-1).repeat(1, 1, 64), is_covers=iscover, silence_latent=silence, seed=[7, 8],
                      audio_cover_strength=strength, non_cover_text_hidden_states=nct, non_cover_text_attention_mask=ncm,
                      shift=req.shift, repaint_mask=rm, clean_src_latents=src if rm is not None else None,
                      repaint_crossfade_frames=cf, repaint_injection_ratio=inj, sampler_mode=req.sampler,
                      dcw_enabled=bool(turbo if req.dcw is None else req.dcw), infer_method=req.method,
                      cover_noise_strength=req.cover_noise)
            if turbo:
                up.update(infer_steps=req.steps)
            else:
                up.update(infer_steps=req.steps, diffusion_guidance_scale=req.guidance, use_adg=req.guidance_mode == "adg",
                          cfg_interval_start=req.cfg_start, cfg_interval_end=req.cfg_end, use_progress_bar=False)
            with torch.no_grad():
                want = ref.generate_audio(**up)["target_latents"]
                noise = torch.cat([torch.randn((1, T, 64), generator=torch.Generator().manual_seed(s)) for s in (7, 8)])
                prep = P.Prepared(src_latents=srcl, target_latents=src, chunk=chunk_, is_cover=iscover, repaint_mask=rm, hints=None,
                                  target_samples=0, src_wave=None, repaint_seconds=None, metas="", caption="", lyrics="", language="",
                                  instruction="")
                cond = P.Condition(text, tmask, lyric, lmask, nct, ncm)
                got = P.sample(mine, cond, prep, refer, order, silence, req, turbo=turbo, noise=noise)
            cmp(f"{kind} generate {task} {kw}", got, want, 1e-3)

        if kind == "turbo":
            run("text2music", steps=8, shift=3.0)
            run("text2music", steps=5, shift=2.0, sampler="heun")
            run("repaint", steps=8, shift=3.0, repaint=(20, 40), repaint_mode="balanced", repaint_strength=0.3)
            run("cover", steps=8, shift=3.0, cover=True, cover_strength=0.5)
            run("cover", steps=8, shift=3.0, cover=True, cover_noise=0.4)

        else:
            run("text2music", steps=6, shift=1.0, guidance=5.0, guidance_mode="apg", dcw=False)
            run("text2music", steps=6, shift=3.0, guidance=5.0, guidance_mode="adg", dcw=True)
            run("text2music", steps=6, shift=1.0, guidance=4.0, cfg_start=0.3, cfg_end=0.8, sampler="heun", dcw=False)
            run("extract", steps=6, shift=1.0, guidance=5.0, dcw=False)
            run("cover", steps=6, shift=1.0, guidance=5.0, cover=True, cover_strength=0.5, cover_noise=0.3, dcw=False)
            run("repaint", steps=6, shift=1.0, guidance=5.0, repaint=(10, 30), repaint_mode="conservative", dcw=False)
    print("ORACLE", "FAIL" if problems else "PASS", problems)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
