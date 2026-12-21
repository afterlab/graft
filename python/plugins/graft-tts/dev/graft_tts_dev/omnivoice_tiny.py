"""An OmniVoice folder of our own: tiny random weights in the real layout (config.json, model.safetensors, tokenizer.json with the control
tokens, audio_tokenizer/ with its config.json and model.safetensors). It makes noise, not speech.

    python -m graft_tts_dev.omnivoice_tiny <folder>      writes it"""

from __future__ import annotations

import json
import string
import sys
from pathlib import Path

import torch

CONTROL = ["<|denoise|>", "<|lang_start|>", "<|lang_end|>", "<|instruct_start|>", "<|instruct_end|>", "<|text_start|>", "<|text_end|>"]
CHARS = [*string.ascii_letters, *string.digits, *" .,!?'()-[]", "\u4f60", "\u597d", "\u3002"]


def config(**over) -> dict:
    llm = {"model_type": "qwen3", "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 2, "num_attention_heads": 4,
           "num_key_value_heads": 2, "head_dim": 8, "rms_norm_eps": 1e-6, "vocab_size": 1100,
           "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"}}
    cfg = {"model_type": "omnivoice", "audio_vocab_size": 1025, "audio_mask_id": 1024, "num_audio_codebook": 8,
           "audio_codebook_weights": [8, 8, 6, 6, 4, 4, 2, 2], "llm_config": llm}
    for k, v in over.items():
        (cfg["llm_config"] if k in llm else cfg)[k] = v
    return cfg


def codec_config() -> dict:
    return {"model_type": "higgs_audio_v2_tokenizer", "sample_rate": 24000, "codebook_size": 1024, "codebook_dim": 8,
            "target_bandwidths": [0.5, 1, 1.5, 2], "semantic_sample_rate": 16000, "downsample_factor": 320,
            "acoustic_model_config": {"model_type": "dac", "encoder_hidden_size": 4, "downsampling_ratios": [8, 5, 4, 2, 3],
                                      "decoder_hidden_size": 64, "upsampling_ratios": [8, 5, 4, 2, 3], "hidden_size": 8},
            "semantic_model_config": {"model_type": "hubert", "hidden_size": 16, "num_hidden_layers": 1, "num_attention_heads": 2,
                                      "intermediate_size": 32, "conv_dim": [8] * 7, "conv_kernel": [10, 3, 3, 3, 3, 2, 2],
                                      "conv_stride": [5, 2, 2, 2, 2, 2, 2], "num_conv_pos_embeddings": 8, "num_conv_pos_embedding_groups": 2,
                                      "feat_extract_norm": "group", "do_stable_layer_norm": False, "mask_time_prob": 0.0}}


def tokenizer_json(folder: Path) -> None:
    """Characters as tokens; the seven control tokens are added tokens, found in the text as they are in Qwen's tokenizer."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    vocab = {"<unk>": 0, **{c: i + 1 for i, c in enumerate(CHARS)}}
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    tok.add_special_tokens(CONTROL)
    tok.save(str(folder / "tokenizer.json"))


def build(folder: Path, seed: int = 0, **over) -> Path:
    from safetensors.torch import save_file

    from graft_tts.omnivoice.codec import build_codec, read_config
    from graft_tts.omnivoice.config import ModelConfig
    from graft_tts.omnivoice.net import OmniVoice

    folder = Path(folder)
    (folder / "audio_tokenizer").mkdir(parents=True, exist_ok=True)
    cfg_json = config(**over)
    (folder / "config.json").write_text(json.dumps(cfg_json, indent=1), encoding="utf-8")
    (folder / "audio_tokenizer" / "config.json").write_text(json.dumps(codec_config(), indent=1), encoding="utf-8")
    tokenizer_json(folder)
    torch.manual_seed(seed)
    net = OmniVoice(ModelConfig.read(cfg_json))
    for p in net.parameters():
        if p.dim() >= 2:
            p.data.normal_(0, 0.2)
    save_file({k: v.contiguous() for k, v in net.state_dict().items()}, str(folder / "model.safetensors"))
    codec = build_codec(read_config(folder / "audio_tokenizer"), meta=False)
    for name, buf in codec.named_buffers():
        if name.endswith("codebook.embed"):
            buf.normal_(0, 1.0)
    save_file({k: v.contiguous() for k, v in codec.state_dict().items()}, str(folder / "audio_tokenizer" / "model.safetensors"))
    return folder


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
