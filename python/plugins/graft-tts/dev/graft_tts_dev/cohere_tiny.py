"""A Cohere Transcribe folder of our own: tiny random weights, a character tokenizer and the real processor classes.

    python -m graft_tts_dev.cohere_tiny <folder>      writes it

The tests and the CPU checks load it like the real one (config.json, model.safetensors, processor_config.json, tokenizer.json,
alignment_tokenizer/). It transcribes noise into letters; nothing here is a model of speech."""

from __future__ import annotations

import string
import sys
from pathlib import Path

import torch

LETTERS = string.ascii_lowercase
LANGS = ["en", "de", "ja", "zh"]
SPECIALS = ["<unk>", "<|nospeech|>", "<pad>", "<|endoftext|>", "<|startoftranscript|>", "<|pnc|>", "<|startofcontext|>", "<|verbatim|>", "<|clean|>",
            "<|unklang|>", *[f"<|{x}|>" for x in LANGS]]
MELS = 16
CHAT_TEMPLATE = (
    "{{- '<|startofcontext|><|startoftranscript|><|pnc|>' -}}"
    "{%- for message in messages if message['role'] == 'user' -%}{%- for c in message['content'] if c['type'] == 'text' -%}"
    "{{- '<|' ~ c['transcript_mode'] ~ '|>' -}}{{- '<|unklang|>' if c['language'] is none else '<|' ~ c['language'] ~ '|>' -}}"
    "{%- endfor -%}{%- endfor -%}")


def _tokenizers():
    from tokenizers import Tokenizer, decoders, models, normalizers
    from transformers import PreTrainedTokenizerFast

    chars = ["▁", *LETTERS]
    vocab = {t: i for i, t in enumerate([*SPECIALS, *chars])}
    text = Tokenizer(models.BPE(vocab=vocab, merges=[], unk_token="<unk>"))
    text.normalizer = normalizers.Sequence([normalizers.Prepend("▁"), normalizers.Replace(" ", "▁")])
    text.decoder = decoders.Sequence([decoders.Replace("▁", " "), decoders.Fuse(), decoders.Strip(" ", 1, 0)])
    fast = PreTrainedTokenizerFast(tokenizer_object=text, unk_token="<unk>", pad_token="<pad>", eos_token="<|endoftext|>",
                                   bos_token="<|startoftranscript|>", extra_special_tokens=SPECIALS[1:])
    # the word timing head's classes: a letter each, the word-start marker last (the blank); punctuation is dropped by the normalizer
    classes = {c: i for i, c in enumerate(["<unk>", *LETTERS, "▁"])}
    align = Tokenizer(models.WordLevel(vocab=classes, unk_token="<unk>"))
    align.normalizer = normalizers.Sequence([normalizers.Replace("▁", " "), normalizers.Replace(" ", ""), normalizers.Replace(".", ""), normalizers.Replace(",", "")])
    from tokenizers import pre_tokenizers

    align.pre_tokenizer = pre_tokenizers.Split("", "isolated")
    return fast, PreTrainedTokenizerFast(tokenizer_object=align, unk_token="<unk>"), len(vocab), len(classes)


def tiny_model(vocab: int, classes: int, start: int, seed: int = 0):
    """The random network: a 4-layer encoder of width 32, a 2-layer decoder, alignment heads on layers 1 and 2."""
    from transformers import CohereAsrV2Config

    from graft_tts.cohere import pipeline

    config = CohereAsrV2Config(
        encoder_config=dict(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64, num_mel_bins=MELS,
                            subsampling_conv_channels=8, conv_kernel_size=5),
        decoder_config=dict(vocab_size=vocab, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                            intermediate_size=64, max_position_embeddings=128, pad_token_id=2, bos_token_id=4, eos_token_id=3,
                            encoder_hidden_size=32),
        alignment_head_config=dict(word_timestamp_layer=1, word_boundary_layer=2, vocab_size=classes, hidden_size=16, kernel_size=3,
                                   word_boundary_dilations=[1, 2]),
        vocab_size=vocab, pad_token_id=2, bos_token_id=4, eos_token_id=3, decoder_start_token_id=start)
    torch.manual_seed(seed)
    model = pipeline.model_class()(config).eval()
    # random weights speak nonsense: no special token, a fixed length, so that the text is letters
    model.generation_config.max_length = 26
    model.generation_config.suppress_tokens = list(range(len(SPECIALS)))
    return model


def build(folder: Path, seed: int = 0) -> Path:
    from transformers import CohereAsrFeatureExtractor, CohereAsrV2Processor

    text, align, vocab, classes = _tokenizers()
    model = tiny_model(vocab, classes, text.convert_tokens_to_ids("▁"), seed)
    extractor = CohereAsrFeatureExtractor(feature_size=MELS, sampling_rate=16000, n_fft=512, win_length=400, hop_length=160, preemphasis=0.97,
                                          dither=0.0, max_audio_clip_s=35, overlap_chunk_second=5)
    processor = CohereAsrV2Processor(extractor, text, align, chat_template=CHAT_TEMPLATE)
    folder.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(folder)
    processor.save_pretrained(folder)
    return folder


if __name__ == "__main__":
    print(build(Path(sys.argv[1])))
