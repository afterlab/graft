# OmniVoice sources

- `net.py`, `config.py`: the network and configuration of k2-fsa/OmniVoice (Apache-2.0, `LICENSE-omnivoice` at the pack root) on plain torch:
  Qwen3's layers (transformers, Apache-2.0) read in both directions with a given mask, the sum of eight codebook embeddings where audio is,
  and the single audio head. Parameter names match the checkpoint.
- `codec.py`: Boson's Higgs Audio v2 tokenizer. The same networks as transformers' `HiggsAudioV2TokenizerModel` (Apache-2.0): DAC's encoder
  and decoder and HuBERT come from transformers; the semantic encoder and the residual quantiser are rewritten, because that file imports
  torchaudio, which Graft does not ship. Resampling is core's. Its weights (`audio_tokenizer/model.safetensors`) are under the Higgs Audio 2
  Community License (`audio_tokenizer/LICENSE` of the model folder); see docs/families/omnivoice.md.
- `text.py`, `languages.py`: sentence chunks, prompt text, the non-verbal marks, the voice attributes, the duration estimate and the
  language table of the same repository (utils/text.py, utils/voice_design.py, utils/duration.py, docs/lang_id_name_map.tsv).
- `audio.py`: the silence removal of the authors' pydub calls reimplemented in numpy (same windows, thresholds and cuts), fades, padding and
  the join of long speech (utils/audio.py). pydub is not installed.
- `pipeline.py`: Graft's own, following `_prepare_inference_inputs`, `_generate_iterative`, `_generate_chunked`,
  `create_voice_clone_prompt` and `_post_process_audio`; the noise of the position choice comes from a CPU generator seeded by the node.
- `loader.py`, `nodes.py`: Graft's own. The `omnivoice` package is never installed (it pulls librosa, pydub, soundfile and more).
- Not ported: text normalisation (`normalize_text`, off by default upstream, needs WeTextProcessing), automatic transcription of the
  reference clip with Whisper (connect a Whisper node), the sampling temperature of the code choice (0 upstream), exact-duration control,
  batch generation, training and LoRA.
- Weights: k2-fsa/OmniVoice, **CC-BY-NC 4.0** (non-commercial); the audio tokenizer inside it is under Boson's Higgs Audio 2 Community License.
