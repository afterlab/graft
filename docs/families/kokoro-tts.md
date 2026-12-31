# Kokoro text to speech

Pack `graft.tts` (`python/plugins/graft-tts`), node **Kokoro speak** (`KokoroSpeak`, category Audio > Speech). Arch ids `kokoro` (the
model folder, kind `tts`) and `spacy_en` (the text front end, kind `g2p_model`). Sources and licences:
`graft_tts/kokoro/SOURCE.md` (network code from hexgrad/kokoro, Apache-2.0; `LICENSE-kokoro`).

## Files

| Declared model | Kind | What it is |
|---|---|---|
| `kokoro-82m` | `tts` (folder) | Kokoro v1.0: `config.json`, `kokoro-v1_0.pth` (a plain tensor dict, loaded with the restricted unpickler), `voices/*.pt` (the 28 English voices) |
| `spacy-en-core-web-sm` | `g2p_model` (folder) | spaCy's English tagger, which Kokoro's pronunciation rules read; downloaded with the model, so nothing is fetched at run time |

## Node

`KokoroSpeak(model, text_front_end, text, voice, speed, pause, seed) -> audio, phonemes`

- `audio` is 24 kHz mono (`graft.AudioValue` `[1, 1, samples]`); the phonemes that were spoken come out as text.
- `voice`: one preset (`af_heart`, `am_adam`, `bf_emma`, `bm_george`, ...) or a blend, `af_heart:0.7,af_bella:0.3` (weights are
  normalised; American and British voices are not mixed). Default `af_heart`.
- `speed` 0.5 to 2 (default 1). A new line starts a new piece; `pause` seconds of silence go between pieces (default 0).
  Long text is cut at sentence ends, then clause ends, then commas, into pieces of at most 510 phonemes.
- `[word](/phonemes/)` sets a pronunciation by hand. `seed` fixes the noise of the vocoder's voiced sources.
- The network runs in fp32 and takes about 330 MB on disk.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: Kokoro has no voice clip, so the name is spoken as a word.

## Limits

- English only (American and British voices). The other 26 voices of the release need an espeak, Japanese or Chinese front
  end; espeak and phonemizer are GPL, so Graft does not ship them: the node says so when such a voice is named.
- A word outside misaki's gold and silver lexicons gets misaki's own out-of-vocabulary rules; what they cannot spell shows as `❓`
  in the phoneme output.
- Voice cloning is not part of Kokoro (see the Chatterbox and Qwen3-TTS nodes).

## Checked

Run with the shipped example on the real files, offline: the blend `af_heart:0.7,af_bella:0.3` makes 7.5 s of 24 kHz mono audio with a 0.6 s gap
between the two lines, and `af_heart` and `bm_george` each read the same text; the phonemes read sensibly (American and British forms) with no `❓`.
`bm_george` itself is band-limited at about 10 kHz (`af_heart` reaches 12 kHz with the same code). The spaCy folder has no `config.json`; Graft lists it
from its marker files.

## Measured for 0.1.0

Kokoro v1.0. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory |
|---|---|---|---|
| [Kokoro text to speech](../../assets/templates/kokoro-speech.graft) | 5.0 s of sound | 2.1 s | – |
| [Kokoro blended voice, two lines](../../python/plugins/graft-tts/examples/kokoro-voices.graft) | 7.5 s of sound | 2.2 s | – |
