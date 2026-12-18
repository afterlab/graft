"""Tiny differential of the MiniMax Music 3 port against diffusers 0.43 (oracle-t214, CPU, offline).

Random tiny weights at the released vocabulary (so the prompt ids and the seeded sampling are the reference's) for the
Qwen3 global LM, the RVQ depth decoder, the condition encoder, the flow transformer and the vocoder; the diffusers
modular pipeline and the Graft port run the same prompt with the same CPU seed through every stage:

    bash dev/oracle-t214.sh --run python <this file> <tokenizer folder> <music tokenizer.json>

(the tokenizer folder holds the release's tokenizer/tokenizer.json and tokenizer_config.json). Checks: prompt ids, frame
hidden states and codes over four 200-frame windows, each window's latents, the stitched-latent decode against the
reference's per-window decode and crop, tiled against untiled decode, and the full / diffusers / pruned layout
conversions.
"""

from __future__ import annotations

import gc
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[6]
for sub in ("python/graft-sdk/src", "python/plugins/graft-core-nodes/src", "python/plugins/graft-music/src"):
    sys.path.insert(0, str(REPO / sub))

FRAMES = 450  # four windows
STEPS = 4
SEED = 1234
CAPTION = "Genre: Synth pop\nBPM: 112\nKey: A minor\nVocals: airy female lead\nInstruments: analog synth, drum machine, bass"
LYRICS = "[Intro]\n[Verse]\nNeon fades along the lane\nFootsteps keep the time of rain\n[Chorus]\nLet the day come into view"


def _randomise(module: torch.nn.Module, gen: torch.Generator) -> None:
    with torch.no_grad():
        for name, prm in module.named_parameters():
            leaf = name.rsplit(".", 1)[-1]
            if leaf in ("alpha", "weight_g"):
                prm.copy_(0.5 + torch.rand(prm.shape, generator=gen))
            elif "norm" in name and leaf == "weight":
                prm.copy_(1.0 + 0.1 * torch.randn(prm.shape, generator=gen))
            else:
                prm.copy_(0.05 * torch.randn(prm.shape, generator=gen))


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.double(), b.double()
    return float((a - b).abs().max() / b.abs().max().clamp_min(1e-30))


def main(tok_folder: str, tok_json: str) -> int:
    from diffusers import FlowMatchEulerDiscreteScheduler
    from diffusers.models import (MiniMaxMusic3ConditionEncoder, MiniMaxMusic3RVQDepthDecoder, MiniMaxMusic3Transformer1DModel,
                                  MiniMaxMusic3Vocoder)
    from diffusers.modular_pipelines.minimax_music3 import MiniMaxMusic3Blocks
    from transformers import Qwen2Tokenizer, Qwen3Config, Qwen3ForCausalLM

    from graft_music.minimax_music3 import dit as mdit
    from graft_music.minimax_music3 import lm as mlm
    from graft_music.minimax_music3 import pipeline, protocol as p
    from graft_music.minimax_music3 import vocoder as mvoc
    from graft_music.minimax_music3.tokenizer import Tokenizer

    gen = torch.Generator().manual_seed(0)
    qcfg = Qwen3Config(vocab_size=p.FULL_VOCAB, hidden_size=512, intermediate_size=512, num_hidden_layers=2, num_attention_heads=4,
                       num_key_value_heads=2, head_dim=128, rms_norm_eps=1e-6, max_position_embeddings=10240, tie_word_embeddings=False,
                       rope_parameters={"rope_theta": 1_000_000.0, "rope_type": "default"})
    qlm = Qwen3ForCausalLM._from_config(qcfg, attn_implementation="sdpa").eval()
    rvq = MiniMaxMusic3RVQDepthDecoder(hidden_size=512, num_layers=2, num_attention_heads=2, intermediate_size=384, audio_vocab_size=64,
                                       num_codebooks=8, max_position_embeddings=16).eval()
    cenc = MiniMaxMusic3ConditionEncoder(condition_hidden_dim=512, num_condition_layers=8, out_dim=64).eval()
    tr = MiniMaxMusic3Transformer1DModel(in_channels=128, condition_dim=64, num_layers=2, num_attention_heads=2, attention_head_dim=64,
                                         ff_inner_dim=96, rotary_dim=32, fourier_embedding_dim=32).eval()
    voc = MiniMaxMusic3Vocoder(latent_channels=128, decoder_input_dim=32, decoder_hidden_dim=64, upsampling_ratios=(8, 8, 4, 2)).eval()
    for m in (qlm, rvq, cenc, tr, voc):
        _randomise(m, gen)
        m.requires_grad_(False)
    sched = FlowMatchEulerDiscreteScheduler(invert_sigmas=True, num_train_timesteps=1, shift=1.0)
    hf_tok = Qwen2Tokenizer.from_pretrained(tok_folder)

    problems: list[str] = []

    def check(what: str, ok: bool, note: str = "") -> None:
        print(f"{'ok  ' if ok else 'FAIL'} {what}{': ' + note if note else ''}")
        if not ok:
            problems.append(what)

    # ---- the Graft port, from the diffusers weights through the layout conversions
    lm_state = {**{k: v.clone() for k, v in qlm.state_dict().items()}, **{f"rvq_depth_decoder.{k}": v.clone() for k, v in rvq.state_dict().items()}}
    canon = mlm.convert(dict(lm_state))
    my_lm = mlm.MusicLM(mlm.Config.from_shapes({k: tuple(v.shape) for k, v in canon.items()}))
    my_lm.load_state_dict(canon, strict=True, assign=True)
    my_lm.eval().requires_grad_(False)
    full = {}  # the full single-file names (separate projections, 200,000-row tables)
    for k, v in qlm.state_dict().items():
        full["model.lm_head.weight" if k == "lm_head.weight" else k] = v.clone()
    for k, v in rvq.state_dict().items():
        k = k.replace("attn.to_q", "self_attn.q_proj").replace("attn.to_k", "self_attn.k_proj").replace("attn.to_v", "self_attn.v_proj")
        k = k.replace("attn.to_out", "self_attn.o_proj")
        for n in ("gate_proj", "up_proj", "down_proj"):
            k = k.replace(f".{n}.", f".mlp.{n}.")
        full["model.audio_extra_embedding.weight" if k == "audio_embeddings.weight" else "model.audio_decoder." + k] = v.clone()
    full_canon = mlm.convert(full)
    check("full single-file layout == diffusers layout after conversion",
          set(full_canon) == set(canon) and all(torch.equal(full_canon[k], canon[k]) for k in canon))
    shapes_meta = mlm.canonical_shapes({k: tuple(v.shape) for k, v in lm_state.items()})
    check("canonical_shapes of the diffusers header", shapes_meta == {k: tuple(v.shape) for k, v in canon.items()})
    del lm_state, canon, full, full_canon
    gc.collect()

    dit_state = {**{k: v.clone() for k, v in tr.state_dict().items()}, **{f"condition_encoder.{k}": v.clone() for k, v in cenc.state_dict().items()}}
    dcanon = mdit.convert(dit_state)
    dshapes = {k: tuple(v.shape) for k, v in dcanon.items()}
    dshapes["diffusion_transformer.transformer.rotary_pos_emb.inv_freq"] = (16,)
    my_dit = mdit.MusicDiT(mdit.Config.from_shapes(dshapes))
    my_dit.load_state_dict(dcanon, strict=True)
    my_dit.eval().requires_grad_(False)
    vcanon = mvoc.convert({k: v.clone() for k, v in voc.state_dict().items()})
    vcfg = mvoc.config({k: tuple(v.shape) for k, v in vcanon.items()})
    my_voc = mvoc.FlowVAEDecoder(vcfg["latent"], vcfg["cin"], vcfg["hidden"], tuple(vcfg["strides"]))
    my_voc.load_state_dict(vcanon, strict=True)
    my_voc.eval().requires_grad_(False)
    check("vocoder detect", mvoc.detect({k: tuple(v.shape) for k, v in voc.state_dict().items()}) is not None)

    tok = Tokenizer(Path(tok_json).read_bytes())
    text = p.prompt_text(CAPTION, LYRICS)
    ids = tok.encode(text)
    ref_ids = hf_tok(text, return_tensors="pt")["input_ids"][0].tolist()
    check("prompt ids == Qwen2Tokenizer", ids == ref_ids, f"{len(ids)} tokens")

    # ---- reference pipeline
    blocks = MiniMaxMusic3Blocks()
    pipe = blocks.init_pipeline()
    pipe.update_components(tokenizer=hf_tok, language_model=qlm, rvq_depth_decoder=rvq, condition_encoder=cenc, transformer=tr,
                           scheduler=sched, vocoder=voc)
    ref = pipe(prompt=CAPTION, lyrics=LYRICS, audio_duration=FRAMES / 25.0, generator=torch.Generator().manual_seed(SEED),
               num_inference_steps=STEPS, output_type="pt", output=["text_ids", "frame_hiddens", "latent_chunks", "audios"])
    check("prompt pair == reference text_ids", torch.equal(p.prompt_pair(ids), ref["text_ids"].cpu()))

    g2 = torch.Generator().manual_seed(SEED)
    hidden, codes, ended = pipeline.generate(my_lm, p.prompt_pair(ids), int(FRAMES / 25.0 * 25.0), generator=g2)
    rh = ref["frame_hiddens"][0]
    check("frame count", hidden.shape == rh.shape, f"{tuple(hidden.shape)} vs {tuple(rh.shape)}, ended {ended}")
    if hidden.shape == rh.shape:
        check("frame hidden states", rel(hidden, rh) < 1e-5, f"rel {rel(hidden, rh):.2e}")
    chunks: list[torch.Tensor] = []
    lat = pipeline.synthesize(my_dit, hidden, steps=STEPS, generator=g2, chunks_out=chunks)
    rc = ref["latent_chunks"]
    check("window count", len(chunks) == len(rc), f"{len(chunks)} windows")
    for i, (a, b) in enumerate(zip(chunks, rc)):
        check(f"window {i} latents", a.shape == b.shape and rel(a, b) < 1e-4, f"{tuple(a.shape)} rel {rel(a, b) if a.shape == b.shape else -1:.2e}")
    # float32 convolutions of different lengths round differently (about 3e-4 on these random weights, everywhere), so the
    # decode comparisons run in float64, where only the receptive field (about 10 latent frames) can differ
    from diffusers.modular_pipelines.minimax_music3.decoders import MiniMaxMusic3VocoderDecodeStep

    dec = MiniMaxMusic3VocoderDecodeStep().init_pipeline()
    dec.update_components(vocoder=voc.double())
    ra = dec(latent_chunks=[c.double() for c in rc], output_type="pt", output="audios").float()
    my_voc.double()
    check("stitch of the windows == synthesize output", torch.equal(pipeline.stitch(chunks), lat))
    wave = mvoc.decode(my_voc, pipeline.stitch([c.double() for c in rc]))  # the reference's windows: the decode path alone
    check("float32 audios shape", ref["audios"].shape == wave.shape, f"{tuple(wave.shape)}")
    check("stitched-latent decode == per-window decode + crop (float64)", wave.shape == ra.shape and rel(wave.clamp(-1, 1), ra) < 1e-6,
          f"{tuple(wave.shape)} vs {tuple(ra.shape)}" + (f", rel {rel(wave.clamp(-1, 1), ra):.2e}" if wave.shape == ra.shape else ""))
    untiled = my_voc(lat.double())
    tiled = mvoc.decode(my_voc, lat.double(), tile=96)
    check("tiled decode == untiled (float64, tile 96, halo 32)", rel(tiled, untiled) < 1e-9, f"rel {rel(tiled, untiled):.2e}")
    print("problems:", len(problems))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
