"""Harness file of the LTX-2.5 family (`python -m graft_core_dev.check_family ltx2`): tiny audio-video transformer, Gemma 4
text encoder with LTX's text projection and video VAE, chains through this pack's nodes and the core Sampler.

The tiny transformer is diffusers' `LTX2VideoTransformer3DModel` with the LTX-2.5 flags (gated attention, cross-attention
AdaLN, prompt AdaLN, keyframe embedding, split RoPE, perturbed attention) at 64 / 32 wide, two blocks, and the two text
connectors (two blocks, 128 registers), written under the reference tensor names (`patchify_proj`, `adaln_single`,
`*_embeddings_connector.transformer_1d_blocks`, `q_norm`) with a `config.transformer` metadata block for the head widths;
a GGUF Q8_0 copy; a PEFT LoRA on reference names. The text encoder is a 48-block Gemma 4 unified 32 wide (49 hidden
states, as the recipe taps) with a word-level tokenizer embedded as `tokenizer_json` and the LTX projection
(`text_embedding_projection.{video,audio}_aggregate_embed`, 49 x 32 -> 64 / 32). The VAE is the LTV conv VAE at base 16.

Chains: the duration head on the prompt (a reference-layout head file), text to video with sound (distilled schedule, CFG 1), the GGUF copy, LoRA 0 / 1, dev at CFG 3 with LTX guidance
(STG on block 1, modality guidance, audio CFG), image to video (frame guide at frame 0), a last-frame keyframe, and
audio to video / video to audio (one part of the base run kept at denoise 0 through Join audio-video latent and
Audio-video part sampling: the kept part must come back bit-exact, the other must change), audio to video from a sound file
(the tiny audio VAE encodes a WAV through graft-media's VAE encode audio, the result is joined, kept and decoded again;
`checks/audio_latent.py` compares the values with the reference's packing), and DFR (stage 1 with keyframe
slots, the spatial upscaler on the canvas and its keyframes, stage 2, one temporal round on the temporal upscaler, the keyframes
rebuilt through the VAE, the tiled epilogue with the audio frozen, trim; tiny spatial and temporal upscaler files).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

NAME = "ltx2"
PLUGIN = "python/plugins/graft-ltx"
MODEL_FOLDER = "ltx"
EXAMPLES = ["examples/ltx-2.5-t2v-distilled.graft", "examples/ltx-2.5-i2v-two-stage.graft", "examples/ltx-2.5-dfr.graft"]
DRY = ("model",)
SIZE, FRAMES, FPS = 64, 9, 24.0
INPUT: dict[str, Path] = {}

_DEC = {"dec.image": (FRAMES, SIZE, SIZE, 3)}
_SPLIT = {"split.audio": (1, 128, round(FRAMES / FPS * 25))}
# DFR: 9 frames pad to a 25-frame canvas (one 24-frame segment), x2 in space, one temporal round (49 frames at 48 fps), x2 in
# space again with rebuilt keyframes, the tiled epilogue, then trimmed to 17 frames (and 17 / 48 s of audio).
_DFR = {"dec.image": (17, SIZE * 4, SIZE * 4, 3), "split.audio": (1, 128, round(17 / 48 * 25) + 1)}
SOUND = 9 * 640 / 16000  # seconds: nine audio latents of 4 mel frames of 160 samples at 16 kHz
_SOUND = {"aenc.latent": (1, 128, 9), "split.audio": (1, 128, 9), "snd2.audio": (1, 2, (9 * 4 - 3) * 480), "snd1.audio": (1, 2, (9 * 4 - 3) * 480),
          "dec.image": (FRAMES, SIZE, SIZE, 3)}
SHAPES = {"sound": _SOUND, "loader": {"empty.latent": (1, 128, (FRAMES - 1) // 8 + 1, SIZE // 32, SIZE // 32)},
          **{n: {**_DEC, **_SPLIT} for n in ("base", "gguf", "lora0", "lora1", "dev", "i2v", "last", "a2v", "v2a")}, "dfr": _DFR}
EQUAL = [("base", "dec.image", "lora0", "dec.image"), ("base", "split.audio", "a2v", "split.audio"),
         ("base", "split.video", "v2a", "split.video"), ("sound", "aenc.latent", "sound", "split.audio"),
         ("sound", "snd1.audio", "sound", "snd2.audio")]
DIFFERENT = [("base", "dec.image", "lora1", "dec.image"), ("base", "dec.image", "i2v", "dec.image"),
             ("base", "dec.image", "last", "dec.image"), ("base", "split.audio", "dev", "split.audio"),
             ("base", "split.video", "a2v", "split.video"), ("base", "split.audio", "v2a", "split.audio")]
SPARSE = {"model": {"kind": "diffusion_model", "arch": "ltx2"}}

HEAD, AHEAD = 32, 16
CONFIG = {"num_attention_heads": 2, "attention_head_dim": HEAD, "cross_attention_dim": 64, "audio_num_attention_heads": 2,
          "audio_attention_head_dim": AHEAD, "audio_cross_attention_dim": 32, "num_layers": 2, "gated_attn": True, "cross_attn_mod": True,
          "audio_gated_attn": True, "audio_cross_attn_mod": True, "rope_type": "split", "use_prompt_embeddings": False,
          "perturbed_attn": True, "ff_bias": False, "audio_ff_bias": True, "use_prompt_adaln_single": True,
          "use_keyframes_abs_pos_embedding": True}
CONNECTOR = {"num_layers": 2, "num_learnable_registers": 128, "rope_base_seq_len": 4096, "rope_theta": 10000.0, "rope_double_precision": True,
             "rope_type": "split", "gated_attention": True, "causal_temporal_positioning": True}
META = {"transformer": {"attention_head_dim": HEAD, "audio_attention_head_dim": AHEAD, "connector_attention_head_dim": HEAD,
                        "audio_connector_attention_head_dim": AHEAD, "ltx_version": "2.5"}}
TE_LAYERS, TE_WIDTH, VOCAB = 48, 32, 64
WORDS = "a red fox runs through snow at dawn with wind and birds singing cat dog the of in on loud quiet music rain".split()


def _ordered() -> None:
    """Collect the core pack, then this pack, as the worker does, before a family module is imported directly: the
    declarations (the core's arch choices included) are recorded in first-import order and hashed against the manifests."""
    from graft import manifest

    root = Path(__file__).resolve().parents[3]
    manifest.collect(root.parent / "graft-core-nodes")
    manifest.collect(root)


def reference_name(key: str) -> str:
    """A diffusers (module) name as the reference file names it (the inverse of `dit.network.rename`)."""
    from graft_ltx.dit.network import RENAMES

    for new, old in (("video_connector.", "video_embeddings_connector."), ("audio_connector.", "audio_embeddings_connector.")):
        if key.startswith(new):
            key = old + key[len(new):].replace("transformer_blocks.", "transformer_1d_blocks.")
    if key.startswith("time_embed."):
        key = "adaln_single." + key[len("time_embed."):]
    elif key.startswith("audio_time_embed."):
        key = "audio_adaln_single." + key[len("audio_time_embed."):]
    for old, new in reversed(RENAMES):
        key = re.sub(re.escape(new) + r"(?![a-z_])" if not new.startswith(".") else re.escape(new), old, key)
    return key


def _dit(seed: int):
    import torch

    from graft_ltx.dit.network import build, rename

    torch.manual_seed(seed)
    connector = {"video": {**CONNECTOR, "num_attention_heads": 2, "attention_head_dim": HEAD},
                 "audio": {**CONNECTOR, "num_attention_heads": 2, "attention_head_dim": AHEAD}}
    from diffusers import LTX2VideoTransformer3DModel
    from diffusers.models.condition_embedders.condition_embedder_ltx2 import LTX2ConnectorTransformer1d

    net = LTX2VideoTransformer3DModel(**CONFIG)
    for name, kw in connector.items():
        setattr(net, f"{name}_connector", LTX2ConnectorTransformer1d(**kw))
    gen = torch.Generator().manual_seed(seed)
    state = {}
    for key, value in net.state_dict().items():
        v = torch.randn(value.shape, generator=gen) * 0.05
        leaf = key.rsplit(".", 1)[-1]
        if "norm" in key and leaf == "weight" and value.ndim == 1:
            v = 1.0 + v
        if key.endswith("learnable_registers"):
            v = v * 20.0
        state[key] = v
    for key in ("proj_out.weight", "audio_proj_out.weight"):
        state[key] = state[key] * 0.03
    ref = {reference_name(k): v for k, v in state.items()}
    bad = [k for k in ref if rename(k) not in state]
    if bad:
        raise SystemExit(f"reference names do not map back: {bad[:5]}")
    del build
    return ref


def _tokenizer_json() -> str:
    from tokenizers import Tokenizer, models, pre_tokenizers

    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3}
    for w in WORDS:
        vocab.setdefault(w, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Split("<bos>", "isolated"), pre_tokenizers.Whitespace()])
    tok.add_special_tokens(["<pad>", "<eos>", "<bos>", "<unk>"])
    return tok.to_str()


def _te(seed: int):
    import torch
    from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig
    from transformers.models.gemma4_unified.modeling_gemma4_unified import Gemma4UnifiedTextModel

    from graft_core.text.encoders.gemma import GEMMA4

    types = (["sliding_attention"] * 5 + ["full_attention"]) * (TE_LAYERS // 6)
    cfg = dict(GEMMA4, vocab_size=VOCAB, hidden_size=TE_WIDTH, intermediate_size=48, num_hidden_layers=TE_LAYERS, num_attention_heads=2,
               num_key_value_heads=1, head_dim=16, global_head_dim=32, num_global_key_value_heads=1, attention_k_eq_v=True,
               num_kv_shared_layers=0, layer_types=types, use_cache=False)
    torch.manual_seed(seed)
    model = Gemma4UnifiedTextModel(Gemma4UnifiedTextConfig(**cfg))
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.normal_(1.0, 0.1) if name.endswith("norm.weight") else p.normal_(0.0, 0.1)
        for mod in model.modules():
            for n, b in list(mod._buffers.items()):
                if n == "layer_scalar":
                    mod._buffers[n] = b.uniform_(0.5, 1.5)
    state = {"model." + k: v.to(torch.bfloat16) for k, v in model.state_dict().items() if "rotary" not in k and "inv_freq" not in k}
    gen = torch.Generator().manual_seed(seed + 1)
    width = TE_WIDTH * (TE_LAYERS + 1)
    for name, out in (("video", CONFIG["cross_attention_dim"]), ("audio", CONFIG["audio_cross_attention_dim"])):
        state[f"text_embedding_projection.{name}_aggregate_embed.weight"] = (torch.randn(out, width, generator=gen) * 0.05).to(torch.bfloat16)
        state[f"text_embedding_projection.{name}_aggregate_embed.bias"] = torch.zeros(out, dtype=torch.bfloat16)
    as_u8 = lambda s: torch.frombuffer(bytearray(s.encode("utf-8")), dtype=torch.uint8).clone()  # noqa: E731
    state["tokenizer_json"] = as_u8(_tokenizer_json())
    state["hf_asset__tokenizer_config.json"] = as_u8(json.dumps({"bos_token": "<bos>", "eos_token": "<eos>", "pad_token": "<pad>",
                                                                 "unk_token": "<unk>"}))
    meta = {"gemma_config": json.dumps({"text_config": {**cfg, "model_type": "gemma4_unified_text"}})}
    return state, meta


def _vae(seed: int):
    import torch

    from graft_ltx.vae import conv
    from graft_ltx.vae.model import STATS

    torch.manual_seed(seed)
    enc = conv.Encoder(conv.DEFAULT_ENCODER, base=16, latent=128)
    dec = conv.Decoder(conv.DEFAULT_DECODER, 128, latent=128)
    state = {**{"encoder." + k: v for k, v in enc.state_dict().items()}, **{"decoder." + k: v for k, v in dec.state_dict().items()}}
    gen = torch.Generator().manual_seed(seed)
    state[STATS[0]] = torch.randn(128, generator=gen) * 0.1
    state[STATS[1]] = 0.5 + torch.rand(128, generator=gen)
    return state


AUDIO_CONFIG = {
    "audio_vae": {"model": {"params": {"ddconfig": {"ch": 16, "ch_mult": [1, 2, 4], "num_res_blocks": 1}}}},
    "vocoder": {"vocoder": {"upsample_initial_channel": 64, "resblock_kernel_sizes": [3], "resblock_dilation_sizes": [[1, 3]]},
                "bwe": {"upsample_initial_channel": 32, "resblock_kernel_sizes": [3], "resblock_dilation_sizes": [[1, 3]]}}}


def _audio_vae(seed: int):
    """The audio VAE with its vocoder in the reference layout (16 wide), with per-feature statistics that all differ, so a
    latent whose features are in another order does not decode to the same sound."""
    import torch

    from graft_ltx.audio.model import STATS, LtxAudioVAE

    torch.manual_seed(seed)
    state = {k: v.contiguous() for k, v in LtxAudioVAE(AUDIO_CONFIG).state_dict().items()}
    gen = torch.Generator().manual_seed(seed)
    for key in ("forward_basis", "inverse_basis"):
        state[f"vocoder.mel_stft.stft_fn.{key}"] = torch.randn(514, 1, 512, generator=gen) * 0.05
    state["vocoder.mel_stft.mel_basis"] = torch.rand(64, 257, generator=gen) * 0.05
    state[STATS[0]] = torch.randn(128, generator=gen) * 0.5
    state[STATS[1]] = 0.5 + torch.rand(128, generator=gen)
    return state


def _wav(path: Path, seconds: float = 1.0, rate: int = 48000) -> Path:
    """Stereo 16-bit test sound: two rising tones and a click every eighth of a second."""
    import wave

    import numpy as np

    t = np.arange(int(seconds * rate)) / rate
    click = ((t * 8) % 1.0 < 0.02) * 0.4
    sound = np.stack([0.3 * np.sin(2 * np.pi * (220 + 300 * t) * t) + click, 0.3 * np.sin(2 * np.pi * (500 + 900 * t) * t) - click], -1)
    with wave.open(str(path), "wb") as out:
        out.setnchannels(2)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(sound, -1, 1) * 32767).astype("<i2").tobytes())
    return path


def _duration(seed: int):
    """A duration head in the reference layout (one MultiheadAttention pooler) under `duration_head.`."""
    import torch

    gen = torch.Generator().manual_seed(seed)
    v, a, w, hid = CONFIG["cross_attention_dim"], CONFIG["audio_cross_attention_dim"], 32, 24
    shapes = {"video_input_proj.weight": (w, v), "video_input_proj.bias": (w,), "video_modality_emb": (w,), "audio_input_proj.weight": (w, a),
              "audio_input_proj.bias": (w,), "audio_modality_emb": (w,), "attention_pooler.query_tokens": (1, w),
              "attention_pooler.cross_attn.in_proj_weight": (3 * w, w), "attention_pooler.cross_attn.in_proj_bias": (3 * w,),
              "attention_pooler.cross_attn.out_proj.weight": (w, w), "attention_pooler.cross_attn.out_proj.bias": (w,),
              "mlp_hidden.weight": (hid, w), "mlp_hidden.bias": (hid,), "mlp_out.weight": (1, hid), "mlp_out.bias": (1,)}
    state = {"duration_head." + k: torch.randn(s, generator=gen) * 0.2 for k, s in shapes.items()}
    state["duration_head.mlp_out.bias"] = torch.full((1,), 1.4)  # about 4 s
    return state


def _upscaler(seed: int, temporal: bool):
    """A latent upscaler (one block each side, 64 wide): spatial x2 or temporal x2, told apart by the upsampler's shape."""
    import torch

    from graft_ltx.upscale.model import LatentUpsampler

    torch.manual_seed(seed)
    net = LatentUpsampler(128, 64, 1, 3, spatial=not temporal, temporal=temporal)
    state = {k: v.contiguous() for k, v in net.state_dict().items()}
    state["final_conv.weight"] = state["final_conv.weight"] * 0.03  # low gain: random bf16 rounding upstream is not amplified
    return state


def write(root: Path, seed: int, repo: Path) -> dict[str, Path]:
    import numpy as np
    import torch
    from PIL import Image

    _ordered()
    from graft_core_dev.tiny import writers

    root.mkdir(parents=True, exist_ok=True)
    dit = _dit(seed)
    te, te_meta = _te(seed + 2)
    files = {
        "model": writers.write_safetensors(root / "tiny-ltx-2.5-distilled.safetensors", dit, dtype=torch.bfloat16,
                                           metadata={"config": json.dumps(META)}),
        "gguf": _write_gguf(root / "tiny-ltx-2.5-distilled-Q8_0.gguf", dit),
        "lora": writers.write_peft_lora(root / "tiny-ltx-lora.safetensors",
                                        {"transformer_blocks.0.attn1.to_q": (64, 64), "transformer_blocks.1.audio_attn2.to_v": (32, 32),
                                         "transformer_blocks.0.ff.net.2": (64, 256)}, prefix="diffusion_model.", seed=seed + 4),
        "te": writers.write_safetensors(root / "tiny-gemma4-ltx.safetensors", te, metadata=te_meta),
        "vae": writers.write_safetensors(root / "tiny-ltx-video-vae.safetensors", _vae(seed + 3), dtype=torch.bfloat16),
        "avae": writers.write_safetensors(root / "tiny-ltx-audio-vae.safetensors", _audio_vae(seed + 8),
                                          metadata={"config": json.dumps(AUDIO_CONFIG)}),
        "duration": writers.write_safetensors(root / "tiny-ltx-duration-head.safetensors", _duration(seed + 5), dtype=torch.bfloat16),
        "spatial": writers.write_safetensors(root / "tiny-ltx-spatial-upscaler-x2.safetensors", _upscaler(seed + 6, False)),
        "temporal": writers.write_safetensors(root / "tiny-ltx-temporal-upscaler-x2.safetensors", _upscaler(seed + 7, True)),
    }
    gen = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    pic = np.stack([xx * 4, yy * 4, (xx + yy) * 2], -1) + gen.integers(0, 32, (SIZE, SIZE, 3))
    INPUT["picture"] = root.parent / "input" / "picture.png"
    INPUT["picture"].parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(pic, 0, 255).astype(np.uint8)).save(INPUT["picture"])
    INPUT["sound"] = _wav(INPUT["picture"].parent / "sound.wav")
    return files


def _write_gguf(path: Path, tensors: dict) -> Path:
    """Q8_0 blocks for 2-D weights whose rows are a multiple of 32, F32 for the rest, and the `config` key the release GGUF
    files carry (the transformer block with the head widths)."""
    import gguf
    import numpy as np

    w = gguf.GGUFWriter(str(path), arch="ltxv")
    w.add_name("tiny")
    w.add_string("config", json.dumps(META))
    for key, t in tensors.items():
        arr = t.float().numpy()
        if key.endswith(".weight") and arr.ndim == 2 and arr.shape[1] % 32 == 0:
            w.add_tensor(key, gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        else:
            w.add_tensor(key, np.ascontiguousarray(arr, dtype=np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def _file(path: Path, kind: str, arch: str | None = None) -> dict:
    out = {"path": str(path), "name": path.name, "kind": kind}
    return {**out, "arch": arch} if arch else out


def chains(files: dict[str, Path]) -> dict[str, list[dict]]:
    def load(role: str = "model", variant: str = "auto") -> dict:
        return {"id": "load", "node": "LoadLTXModel", "inputs": {"file": _file(files[role], "diffusion_model"), "variant": variant,
                                                                 "weight_dtype": "auto", "memory_mode": "auto"}}

    te = {"id": "te", "node": "LoadLTXTextEncoder", "inputs": {"file": _file(files["te"], "text_encoder"), "weight_dtype": "auto", "device": "auto"}}
    pos = {"id": "pos", "node": "TextEncodeLTX", "inputs": {"clip": {"$from": "te.clip"}, "text": "a red fox runs through snow with wind",
                                                            "fps": FPS}}
    neg = {"id": "neg", "node": "TextEncodeLTX", "inputs": {"clip": {"$from": "te.clip"}, "text": "music", "fps": FPS}}
    vae = {"id": "vae", "node": "LoadVAE", "inputs": {"vae": _file(files["vae"], "vae", "ltx2"), "dtype": "fp32"}}
    empty = {"id": "empty", "node": "EmptyLTXLatent", "inputs": {"width": SIZE, "height": SIZE, "frames": FRAMES, "fps": FPS, "batch": 1}}
    prompt = [te, pos, neg, vae, empty]

    def rest(model: str = "load.model", *, cfg: float = 1.0, steps: int = 8, cond: str = "pos.conditioning", ncond: str = "neg.conditioning",
             latent: str = "empty.latent", seed: int = 7, sid: str = "sample", pid: str = "split", did: str = "dec"):
        return [
            {"id": sid, "node": "Sampler", "inputs": {"model": {"$from": model}, "positive": {"$from": cond}, "negative": {"$from": ncond},
                                                      "latent": {"$from": latent}, "seed": seed, "steps": steps, "cfg": cfg,
                                                      "sampler": "euler", "scheduler": "simple", "denoise": 1.0}},
            {"id": pid, "node": "SplitAVLatent", "inputs": {"latent": {"$from": f"{sid}.latent"}}},
            {"id": did, "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": f"{pid}.video"}, "tiled": False}},
        ]

    def keep(part: str) -> list[dict]:
        """A2V (part audio) / V2A (part video): the base run's part is kept (denoise 0) while the other is generated anew."""
        other = "video" if part == "audio" else "audio"
        return [*rest(sid="sample0", pid="split0", did="dec0"),
                {"id": "esplit", "node": "SplitAVLatent", "inputs": {"latent": {"$from": "empty.latent"}}},
                {"id": "join", "node": "JoinAVLatent", "inputs": {part: {"$from": f"split0.{part}"}, other: {"$from": f"esplit.{other}"}}},
                {"id": "avp", "node": "AVPartSampling", "inputs": {"model": {"$from": "load.model"}, "part": part, "denoise": 0.0, "shift": 0.0}},
                *rest("avp.model", latent="join.latent", seed=8)]

    def sound() -> list[dict]:
        """Audio to video from a sound file, as examples/ltx-2.5-audio-to-video.graft wires it."""
        avae = {"$from": "avae.vae"}
        return [
            {"id": "avae", "node": "LoadVAE", "inputs": {"vae": _file(files["avae"], "vae", "ltx2"), "dtype": "fp32"}},
            {"id": "wav", "node": "LoadAudioClip", "inputs": {"file": {"path": str(INPUT.get("sound", ""))}, "start": 0.0, "duration": SOUND,
                                                              "sample_rate": 0}},
            {"id": "aenc", "node": "VAEEncodeAudio", "inputs": {"vae": avae, "audio": {"$from": "wav.audio"}}},
            {"id": "snd1", "node": "VAEDecodeAudio", "inputs": {"vae": avae, "latent": {"$from": "aenc.latent"}}},
            {"id": "esplit", "node": "SplitAVLatent", "inputs": {"latent": {"$from": "empty.latent"}}},
            {"id": "join", "node": "JoinAVLatent", "inputs": {"video": {"$from": "esplit.video"}, "audio": {"$from": "aenc.latent"}}},
            {"id": "avp", "node": "AVPartSampling", "inputs": {"model": {"$from": "load.model"}, "part": "audio", "denoise": 0.0, "shift": 0.0}},
            *rest("avp.model", latent="join.latent", seed=8),
            {"id": "snd2", "node": "VAEDecodeAudio", "inputs": {"vae": avae, "latent": {"$from": "split.audio"}}},
        ]

    lora = lambda s: {"id": "lora", "node": "LoadLoRA", "inputs": {"model": {"$from": "load.model"}, "lora": _file(files["lora"], "lora"),  # noqa: E731
                                                                   "strength_model": s, "strength_clip": 0.0}}
    guidance = {"id": "guid", "node": "LTXGuidance", "inputs": {"model": {"$from": "load.model"}, "stg": 1.0, "modality": 3.0, "audio_cfg": 4.0,
                                                                "audio_stg": 1.0, "audio_modality": 3.0, "stg_blocks": "1"}}
    pic = {"id": "pic", "node": "LoadImage", "inputs": {"file": {"path": str(INPUT.get("picture", ""))}}}

    def dfr() -> list[dict]:
        """Stage 1 with keyframe slots, x2 (keyframes upscaled), stage 2, one temporal round, x2 (keyframes rebuilt), the tiled
        epilogue with the keyframes pinned and the audio frozen, trim, decode."""
        m, p = {"$from": "load.model"}, {"$from": "pos.conditioning"}

        def pas(nid, latent, *, keyframes=None, sigmas="1, 0.99375, 0.975, 0.725", mode="slots", freeze=False, tiles=0):
            inputs = {"model": m, "positive": p, "latent": {"$from": latent}, "seed": 9, "sigmas": sigmas, "mode": mode,
                      "keyframe_strength": 1.0, "freeze_audio": freeze, "frame_tiles": tiles}
            if keyframes:
                inputs["keyframes"] = {"$from": keyframes}
            return {"id": nid, "node": "LTXDFRSample", "inputs": inputs}

        def up(nid, latent, keyframes, method):
            return {"id": nid, "node": "LTXDFRUpscale", "inputs": {"latent": {"$from": latent}, "keyframes": {"$from": keyframes},
                                                                   "upscaler": _file(files["spatial"], "latent_upscaler", "ltx2"),
                                                                   "vae": {"$from": "vae.vae"}, "keyframes_method": method}}

        return [
            pas("d1", "empty.latent"),
            up("u1", "d1.latent", "d1.keyframes", "upscale"),
            pas("d2", "u1.latent", keyframes="u1.keyframes", sigmas="0.909375, 0.725, 0.421875"),
            {"id": "tr", "node": "LTXDFRTemporalRefine", "inputs": {
                "model": m, "positive": p, "latent": {"$from": "d2.latent"}, "keyframes": {"$from": "d2.keyframes"},
                "upscaler": _file(files["temporal"], "latent_upscaler", "ltx2"), "vae": {"$from": "vae.vae"}, "seed": 10,
                "sigmas": "0.975, 0.909375, 0.725, 0.421875", "eta": 0.5}},
            up("u2", "tr.latent", "tr.keyframes", "rebuild"),
            pas("d3", "u2.latent", keyframes="u2.keyframes", sigmas="0.909375, 0.725, 0.421875", mode="pinned", freeze=True, tiles=2),
            {"id": "trim", "node": "LTXDFRTrim", "inputs": {"latent": {"$from": "d3.latent"}, "keyframes": {"$from": "u2.keyframes"}}},
            {"id": "split", "node": "SplitAVLatent", "inputs": {"latent": {"$from": "trim.latent"}}},
            {"id": "dec", "node": "VAEDecode", "inputs": {"vae": {"$from": "vae.vae"}, "latent": {"$from": "split.video"}, "tiled": False}},
        ]

    def guides(frame: int) -> list[dict]:
        return [pic, {"id": "fg", "node": "FrameGuide", "inputs": {"image": {"$from": "pic.image"}, "frame_index": frame, "strength": 1.0,
                                                                     "role": "keyframe"}},
                {"id": "ag", "node": "LTXApplyGuides", "inputs": {"positive": {"$from": "pos.conditioning"}, "negative": {"$from": "neg.conditioning"},
                                                                  "vae": {"$from": "vae.vae"}, "latent": {"$from": "empty.latent"},
                                                                  "guides": {"$from": "fg.guides"}, "crf": 0, "downscale": 1}}]

    return {
        "loader": [load(), te, pos, empty],
        "duration": [load(), te, pos, {"id": "dur", "node": "LTXDuration", "inputs": {
            "model": {"$from": "load.model"}, "positive": {"$from": "pos.conditioning"},
            "duration_head": _file(files["duration"], "model_patch"), "fps": FPS, "min_seconds": 1.0, "max_seconds": 20.0}}],
        "base": [load(), *prompt, *rest()],
        "gguf": [load("gguf"), *prompt, *rest()],
        "lora0": [load(), lora(0.0), *prompt, *rest("lora.model")],
        "lora1": [load(), lora(1.0), *prompt, *rest("lora.model")],
        "dev": [load(variant="dev"), guidance, *prompt, *rest("guid.model", cfg=3.0, steps=3)],
        "i2v": [load(), *prompt, *guides(0), *rest(cond="ag.positive", ncond="ag.negative")],
        "last": [load(), *prompt, *guides(-1), *rest(cond="ag.positive", ncond="ag.negative")],
        "a2v": [load(), *prompt, *keep("audio")],
        "v2a": [load(), *prompt, *keep("video")],
        "sound": [load(), *prompt, *sound()],
        "dfr": [load(), *prompt, *dfr()],
    }


def dry(header: dict):
    """The transformer on meta (config from the header's shapes and the release flags) against the renamed file keys; a
    Gemma text-encoder header through the encoder package's dry report."""
    _ordered()
    from graft_core_dev.tiny.dry import DryReport, dry_load

    from graft_core.toolkit.weights import strip_prefixes
    from graft_ltx.dit.network import PREFIXES, build, config_from, rename

    table = strip_prefixes(header, PREFIXES)
    if "audio_patchify_proj.weight" not in table:
        return DryReport(error="not an LTX-2.x audio-video transformer header")

    def shapes_of(s):
        return {k: tuple(v) for k, v in s.items()}

    def make(s):
        from graft_ltx.dit.network import UnsupportedTransformer

        shapes = shapes_of(strip_prefixes(s, PREFIXES))
        try:
            cfg, conn = config_from(shapes)
        except UnsupportedTransformer:  # the tiny file: its head widths are in its metadata, which a header table lacks
            cfg, conn = config_from(shapes, {"config": json.dumps(META)})
        return build(cfg, conn)

    def names(s):
        return {rename(k): tuple(v) for k, v in strip_prefixes(s, PREFIXES).items()}

    return dry_load(header, make, names)


def _host_for(plugin_dir: Path):
    from graft_worker import _protocol as p

    from graft_core_dev.tools.node_harness import NodeHost

    from graft_core_dev.tiny import chain

    repo = Path(__file__).resolve().parents[6]
    host = NodeHost(repo / "python/plugins/graft-core-nodes")
    roots = (Path(plugin_dir).resolve(), (repo / "python/plugins/graft-media").resolve())  # graft-media: the audio file and audio VAE nodes
    for root in roots:
        manifest = json.loads((root / "graft-plugin.json").read_text(encoding="utf-8"))
        host.plugins.load(p.PluginLoad(name=manifest["name"], version=manifest["version"], root=str(root), manifest_hash=manifest["manifest_hash"]))
    # This replaces every harness's host_for in the process: the packs another harness names beside its own (`WITH`) are loaded too.
    for other in chain.BESIDE.get(roots[0], ()):
        if Path(other).resolve() not in (*roots, (repo / "python/plugins/graft-core-nodes").resolve()):
            chain._load_beside(host, other)
    return host


def _install_host() -> None:
    from graft_core_dev.tiny import chain

    chain.host_for = _host_for


_install_host()
