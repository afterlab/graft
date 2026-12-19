# Kokoro speak

Speak text with Kokoro-82M (24 kHz, English voices). `voice` is one preset (af_heart, bm_george, ...) or a blend (af_heart:0.7,af_bella:0.3; American and British voices are not mixed). `speed` stretches speech; a new line starts a new piece, `pause` seconds of silence go between pieces. Markup [word](/phonemes/) sets a pronunciation. The phonemes that were spoken come out as text. Runs offline.

## Inputs

- **model** (`ModelDir<tts>`)
- **Text front end** (`ModelDir<g2p_model>`): spaCy English folder (en_core_web_sm) Kokoro's pronunciation rules read.
- **text** (`String`, default "")
- **voice** (`String`, default af_heart): A preset voice, or a blend: af_heart:0.7,af_bella:0.3.
- **speed** (`Float`, default 1.0)
- **pause** (`Float`, default 0.0, advanced): Seconds of silence between pieces.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}, advanced): Noise of the vocoder's voicing.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **audio** (`Audio`)
- **phonemes** (`String`)

Node type `graft.tts@1.0/KokoroSpeak`, category `audio/speech`.
