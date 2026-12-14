# Qwen3-TTS sources

- `net.py`, `config.py`: the networks and configuration of QwenLM/Qwen3-TTS (Apache-2.0, `LICENSE-qwen3tts` at the pack root) rewritten
  on plain torch: the talker LM (Qwen3 decoder layers with RoPE), the code predictor (15 fine codebooks), the ECAPA-style speaker
  encoder (Base models) and the 12.5 Hz speech tokenizer's decoder (hop 1920, 24 kHz). Parameter names match the checkpoints. Batch
  size is one, so the talker's multimodal RoPE reduces to plain RoPE; the KV cache is a list of tensors. The `qwen-tts` package is
  never installed (it pins transformers 4.57.3 and accelerate 1.12.0 and needs torchaudio and sox).
- `loader.py`: loads a model folder; the speech tokenizer's encoder (used to code a reference clip) is transformers' Mimi model
  (Apache-2.0) built from the tokenizer's config, with the checkpoint keys mapped; the text tokenizer is transformers' Qwen2 BPE.
- `pipeline.py`: Graft's own: the prompt layout of the three model types (Base in-context or x-vector only, CustomVoice,
  VoiceDesign), the sampling loop with a plain KV cache, streaming chunks, cancel, seeds.
- `audio.py`: Graft's shared dsp module (resampling, mel filters) in place of librosa and torchaudio.
- `nodes.py`: Graft's own (the node, the model rule).
- Weights: Qwen/Qwen3-TTS-12Hz-{0.6B,1.7B}-{Base,CustomVoice} and Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign (Apache-2.0), each with the
  shared `speech_tokenizer/` folder.
