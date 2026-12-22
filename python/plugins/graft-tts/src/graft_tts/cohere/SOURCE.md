# Cohere Transcribe 2.0: where the code comes from

- The network, the feature extractor, the tokenizers and the word timing (`CohereAsrV2ForConditionalGeneration`, `CohereAsrV2Processor`) are
  Hugging Face transformers' own (Apache-2.0, in the locked 5.27.*); Graft runs them as they are, the way it runs Whisper.
- `ctc.py` is written for Graft (Apache-2.0): CTC forced alignment and token merging in numpy, standing in for the two torchaudio
  functions the processor calls, so that no torchaudio package is needed. It is put into the processor's module by `ctc.install()`.
- Weights: CohereLabs/cohere-transcribe-2.0 and CohereLabs/cohere-transcribe-2.0-nano (Apache-2.0, not gated).
