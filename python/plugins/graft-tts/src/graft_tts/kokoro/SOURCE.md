# Kokoro sources

- `custom_stft.py`, `istftnet.py`, `modules.py`: copied from hexgrad/kokoro (Apache-2.0, `LICENSE-kokoro` at the pack root);
  they derive from yl4579/StyleTTS2 (MIT) and the iSTFTNet vocoder. No change except imports.
- `model.py`: Graft's loader and forward pass (same computation as upstream's `KModel`), `g2p.py` and `pipeline.py`: Graft's own.
- Grapheme to phoneme: bare `misaki` (Apache-2.0) with its gold and silver English lexicons and its spaCy part-of-speech tagging.
  The `espeak` fallback of upstream is not used (espeak-ng and phonemizer are GPL): a word outside the lexicons gets
  misaki's own out-of-vocabulary rules, and what they cannot spell is shown as `❓` in the phoneme output. English voices only.
- The spaCy English tagger (`en_core_web_sm`, MIT) is a declared model download, so nothing is fetched at run time.
- Weights: hexgrad/Kokoro-82M (Apache-2.0), `kokoro-v1_0.pth`, `config.json`, `voices/*.pt`.
