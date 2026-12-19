# Chatterbox speak

Speak text with Chatterbox (24 kHz), cloning the voice of a short reference clip. The folder decides the model: English (exaggeration and cfg_weight steer emotion and pacing), Turbo (350M, fast, paralinguistic tags in the text: [laugh], [chuckle], [cough] ...; needs a reference over 5 s; ignores exaggeration, cfg_weight and min_p) and multilingual V3 (23 languages, pick language). Without a reference the model's built-in voice is used. Long text is spoken in pieces at sentence ends. Every clip carries Perth's inaudible watermark, as upstream does; turn watermark off to leave it out. Runs offline.

## Inputs

- **model** (`ModelDir<tts>`)
- **Watermark network** (`ModelDir<watermark>`, optional): Perth's watermark network (perth-implicit in Models), needed while watermark is on.
- **text** (`String`, default "")
- **reference** (`Audio`, optional): The voice to clone: a clean clip of 6 s or more (Turbo: over 5 s). Empty: built-in voice.
- **language** (`String`, default en): Multilingual model only. Japanese, Hebrew, Chinese and Russian are spoken from the text as it is written (the model's own text helpers for them are not part of Graft), so they can sound less clean.
- **exaggeration** (`Float`, default 0.5): Emotion intensity. Higher is more expressive and faster; lower cfg_weight with it.
- **cfg_weight** (`Float`, default 0.5): Guidance towards the reference's pacing. 0 also stops an accent from the reference leaking into another language.
- **temperature** (`Float`, default 0.8, advanced)
- **top_p** (`Float`, default 0.0, advanced): 0 = the model's own default (1.0; Turbo 0.95).
- **min_p** (`Float`, default 0.05, advanced)
- **top_k** (`Int`, default 1000, advanced): Turbo only.
- **repetition_penalty** (`Float`, default 1.2, advanced)
- **pause** (`Float`, default 0.0, advanced): Seconds of silence between spoken pieces.
- **normalize_loudness** (`Bool`, default true, advanced): Turbo: level the reference clip to -27 LUFS first.
- **watermark** (`Bool`, default true, advanced): Add Perth's inaudible watermark (on by default, as upstream). Off leaves the speech unmarked.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **audio** (`Audio`)

Node type `graft.tts@1.0/ChatterboxSpeak`, category `audio/speech`.
