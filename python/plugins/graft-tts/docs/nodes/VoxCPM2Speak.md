# VoxCPM2 speak

Speak text with VoxCPM2 (48 kHz, 30 languages and Chinese dialects, no language setting needed). With nothing else wired it speaks in a voice of its own; a voice description ("a young woman, gentle and sweet voice") designs one. A reference clip clones its voice, and the description then steers the style ("slightly faster, cheerful tone"). With the clip's transcript in reference_text the model continues the clip: the closest clone. The speech appears in the Audio preview as it is made (stream). Runs offline.

## Inputs

- **model** (`ModelDir<tts>`)
- **text** (`String`, default "")
- **voice** (`String`, optional, default ""): Voice design (no reference) or style control (with a reference): gender, age, tone, emotion, pace.
- **reference** (`Audio`, optional): A clip of the voice to clone (a few seconds of clean speech).
- **reference_text** (`String`, optional, default ""): What the reference clip says, word for word: the model then continues the clip (ultimate cloning).
- **cfg** (`Float`, default 2.0): Guidance: higher follows the text and the description more closely.
- **steps** (`Int`, default 10): Diffusion steps per 0.16 s of speech.
- **stream** (`Bool`, default true, advanced): Play the speech in the Audio preview while it is made. Off: a run that does not stop by itself is tried again with the next seed (up to three times), as the authors' code does.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **audio** (`Audio`)

Node type `graft.tts@1.0/VoxCPM2Speak`, category `audio/speech`.
