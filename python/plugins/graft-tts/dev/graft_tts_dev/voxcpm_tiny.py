"""A VoxCPM2 folder of our own: tiny random weights in the real layout (config.json, model.safetensors, audiovae.pth with weight-norm
pairs, a character tokenizer in tokenizer.json). It makes noise, not speech.

    python -m graft_tts_dev.voxcpm_tiny <folder>      writes it"""

from __future__ import annotations

import json
import string
import sys
from pathlib import Path

import torch

SPECIALS = ["<unk>", "<s>", "</s>"]
CHARS = ["\u2581", *string.ascii_letters, *string.digits, *" .,!?'()-", "\u4f60", "\u597d"]


def config(**over) -> dict:
    lm = {"bos_token_id": 1, "eos_token_id": 2, "hidden_size": 32, "intermediate_size": 64, "max_position_embeddings": 64, "num_attention_heads": 4,
          "num_hidden_layers": 2, "num_key_value_heads": 2, "rms_norm_eps": 1e-5, "rope_theta": 10000, "kv_channels": 8,
          "rope_scaling": {"type": "longrope", "long_factor": [1.0, 1.5, 2.0, 3.0], "short_factor": [1.0, 1.1, 1.3, 1.7],
                           "original_max_position_embeddings": 32},
          "vocab_size": 128, "use_mup": False, "scale_emb": 12, "dim_model_base": 256, "scale_depth": 1.4}
    cfg = {"architecture": "voxcpm2", "lm_config": lm, "patch_size": 2, "feat_dim": 8, "scalar_quantization_latent_dim": 16,
           "scalar_quantization_scale": 9, "residual_lm_num_layers": 1, "residual_lm_no_rope": True,
           "encoder_config": {"hidden_dim": 16, "ffn_dim": 32, "num_heads": 2, "num_layers": 1, "kv_channels": 8},
           "dit_config": {"hidden_dim": 16, "ffn_dim": 32, "num_heads": 2, "num_layers": 1, "kv_channels": 8, "mean_mode": False,
                          "cfm_config": {"sigma_min": 1e-6, "solver": "euler", "t_scheduler": "log-norm", "inference_cfg_rate": 2.0}},
           "audio_vae_config": {"encoder_dim": 4, "encoder_rates": [2, 5], "latent_dim": 8, "decoder_dim": 16, "decoder_rates": [5, 3, 2],
                                "sr_bin_boundaries": [20000, 30000, 40000], "sample_rate": 16000, "out_sample_rate": 48000},
           "max_length": 1024, "device": "cuda", "dtype": "bfloat16"}
    for k, v in over.items():
        (cfg["lm_config"] if k in lm else cfg)[k] = v
    return cfg


def tokenizer_json(folder: Path) -> None:
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers

    vocab = {t: i for i, t in enumerate(SPECIALS)}
    for i, t in enumerate(CHARS):
        vocab[t] = 3 + i
    vocab["\u4f60\u597d"] = len(vocab)  # one piece of two CJK characters: split again, as upstream does
    vocab["\u2581a"] = len(vocab)
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[("\u4f60", "\u597d"), ("\u2581", "a")], unk_token="<unk>", fuse_unk=True, byte_fallback=False))
    tok.normalizer = normalizers.Sequence([normalizers.Prepend("\u2581"), normalizers.Replace(" ", "\u2581")])
    tok.pre_tokenizer = pre_tokenizers.Metaspace(replacement="\u2581", prepend_scheme="never", split=False)
    tok.decoder = decoders.Sequence([decoders.Replace("\u2581", " "), decoders.Fuse(), decoders.Strip(" ", 1, 0)])
    tok.add_special_tokens(SPECIALS)
    tok.save(str(folder / "tokenizer.json"))
    (folder / "tokenizer_config.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>",
                                                              "tokenizer_class": "LlamaTokenizerFast"}), encoding="utf-8")
    (folder / "special_tokens_map.json").write_text(json.dumps({"bos_token": "<s>", "eos_token": "</s>", "unk_token": "<unk>"}), encoding="utf-8")


def weight_norm_pairs(state: dict[str, torch.Tensor], convs: set[str]) -> dict[str, torch.Tensor]:
    """Plain conv weights as the checkpoint's weight_g / weight_v pairs (a random length per output, the direction kept)."""
    out = {}
    gen = torch.Generator().manual_seed(3)
    for k, v in state.items():
        stem = k[: -len(".weight")]
        if k.endswith(".weight") and stem in convs:
            g = torch.rand((v.shape[0],) + (1,) * (v.dim() - 1), generator=gen) + 0.5
            out[stem + ".weight_g"], out[stem + ".weight_v"] = g, v * 3.0
        else:
            out[k] = v
    return out


def build(folder: Path, seed: int = 0, **over) -> Path:
    from safetensors.torch import save_file

    from graft_tts.voxcpm.config import ModelConfig
    from graft_tts.voxcpm.loader import build as build_bundle
    from graft_tts.voxcpm.vae import CausalConv, CausalConvTranspose

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cfg = config(**over)
    (folder / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    tokenizer_json(folder)
    torch.manual_seed(seed)
    b = build_bundle(ModelConfig.read(cfg), meta=False)
    for name, p in b.named_parameters():
        if p.dim() >= 2 or name.endswith("special_token"):
            p.data.normal_(0, 0.3)
        elif name.endswith("alpha"):
            p.data.uniform_(0.5, 1.5)
    save_file({k: v.contiguous() for k, v in b.model.state_dict().items()}, str(folder / "model.safetensors"))
    convs = {n for n, m in b.audio_vae.named_modules() if isinstance(m, (CausalConv, CausalConvTranspose))}
    torch.save({"metadata": {"note": "tiny"}, "state_dict": weight_norm_pairs(b.audio_vae.state_dict(), convs)}, folder / "audiovae.pth")
    return folder


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
