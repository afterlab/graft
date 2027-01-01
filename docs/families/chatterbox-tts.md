# Chatterbox text to speech and voice cloning

Pack `graft.tts` (`python/plugins/graft-tts`), nodes **Chatterbox speak** (`ChatterboxSpeak`) and **Perth watermark detect**
(`PerthDetect`), category Audio > Speech. Arch ids `chatterbox`, `chatterbox_turbo`, `chatterbox_multilingual` (kind `tts`, folders).
Sources and licences: `graft_tts/chatterbox/SOURCE.md` (resemble-ai/chatterbox and Perth, MIT; s3tokenizer, Apache-2.0).

## Files

| Declared model | Folder holds | Size |
|---|---|---|
| `chatterbox-english` | `ve`, `t3_cfg`, `s3gen`, `tokenizer.json`, `conds.pt` (a built-in voice) | 3.2 GB |
| `chatterbox-turbo` | `ve`, `t3_turbo_v1`, `s3gen_meanflow`, GPT-2 tokenizer files, `conds.pt` | 3.0 GB |
| `chatterbox-multilingual` | `ve`, `t3_mtl23ls_v3`, `s3gen`, grapheme tokenizer, `Cangjie5_TC.json`, `conds.pt` | 3.2 GB |
| `perth-implicit` (kind `watermark`, arch `perth`) | Perth's watermark network: upstream's `perth_net_250000.pth.tar` and `hparams.yaml` from resemble-ai/Perth at a pinned commit | 37 MB |

The variant is read from the files in the folder. The Perth checkpoint is read with torch's restricted unpickler (`weights_only`),
so no pickled code runs.

## Node

`ChatterboxSpeak(model, watermark_model?, text, reference?, language, exaggeration, cfg_weight, temperature, top_p, min_p, top_k, repetition_penalty, pause, normalize_loudness, watermark, seed) -> audio`

- `audio` is 24 kHz mono (`[1, 1, samples]`). `reference` is any Audio value (first batch item, channels averaged); 6 s or more is
  read (Turbo reads up to 15 s and needs more than 5 s). With no reference the folder's `conds.pt` voice is used.
- English and multilingual: `exaggeration` (default 0.5) and `cfg_weight` (default 0.5) as upstream; `cfg_weight` 0 keeps a reference
  accent out of another language. Turbo ignores exaggeration, cfg_weight and min_p (as upstream) and takes tags in the text:
  `[laugh]`, `[chuckle]`, `[cough]` and the others in its tokenizer. `top_p` 0 means the model's default (1.0, Turbo 0.95).
- `language` picks one of 23 languages for the multilingual model (ar da de el en es fi fr he hi it ja ko ms nl no pl pt ru sv sw tr zh).
- Text longer than about 300 characters is spoken in pieces at sentence ends (`pause` seconds between them); one piece is capped at
  1000 speech tokens (about 40 s).
- **Watermark**: Perth's inaudible watermark is on by default, as upstream, and the `watermark` toggle turns it off.
  The network comes from `watermark_model` (the `perth-implicit` folder); with watermark on and no network installed, the node
  stops with a message that names the model to download. `PerthDetect(audio, model) -> score, watermarked` reads it back with the
  same folder (about 1 on a marked clip, about 0 on an unmarked one).
- fp32 networks, 3 GB on the GPU; runs offline.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: a name at the very start of the text (`@mira: Good morning`) chooses the voice (the asset's sound goes to `reference`) and is not spoken. Anywhere else it is spoken as a word.

## Limits

- Japanese text goes in as written: upstream converts kanji to hiragana through pykakasi (GPL), which is not shipped. Chinese is not
  word-segmented (upstream uses pkuseg when installed) and each character gets its Cangjie code; Hebrew diacritics (dicta_onnx)
  and Russian stress marks (a separate package) are skipped. The model was trained with those helpers, so those languages
  may sound a little less clean than upstream.
- Resampling and mel filters come from Graft's own dsp module (windowed sinc instead of soxr), so output differs from upstream's
  numbers by small amounts, not by quality.
- No voice conversion (upstream's `vc.py`) and no Nano checkpoint.

## Checked

English, Turbo and multilingual (French) ran with a cloned reference voice, offline; all three give
24 kHz mono audio whose length matches the text, and Whisper reads the English and French text back. The Perth detector scores 1.0 on the English and Turbo
clips with the watermark on and about 0 (0.00005) on the French clip made with it off. Turbo accepts the `[chuckle]` tag (it reaches the model as a
token), but the laugh is not always clear in the sound. Speed per second of audio after loading: Turbo about 92 speech tokens per second, English 53,
multilingual 36 (25 tokens make one second).

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 8 GB |
|---|---|---|---|---|
| [Chatterbox speak in a cloned voice](../../assets/templates/chatterbox-clone.graft) | 3.5 s of sound | 9.6 s | 3.7 GB | 8.6 s, 3.7 GB |
| [Chatterbox clone a voice in three models](../../python/plugins/graft-tts/examples/chatterbox-clone.graft) | 5.0 s of sound | 19 s | 9.8 GB | 24 s, 4.0 GB |
