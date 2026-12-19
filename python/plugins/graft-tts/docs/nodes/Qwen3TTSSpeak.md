# Qwen3-TTS speak

Speak text with Qwen3-TTS (24 kHz, 12.5 Hz speech tokens, 10 languages). The folder decides the mode: Base clones the voice of a reference clip (3 s or more; with reference_text the model continues the clip, with x_vector_only it keeps only the speaker's timbre), CustomVoice speaks as one of 9 built-in speakers (the 1.7B model also takes an instruct line for style and emotion), VoiceDesign invents a voice from the description in instruct. The speech appears in the Audio preview as it is made (stream). Runs offline.

## Inputs

- **model** (`ModelDir<tts>`)
- **text** (`String`, default "")
- **language** (`String`, default auto): auto lets the model pick from the text.
- **reference** (`Audio`, optional): Base only: the voice to clone, a clean clip of 3 s or more.
- **reference_text** (`String`, optional, default ""): Base only: what the reference clip says (needed unless x_vector_only is on).
- **x_vector_only** (`Bool`, default false): Base only: keep just the speaker's timbre from the reference, no transcript needed; the voice is less close.
- **speaker** (`String`, default ""): CustomVoice only: one of the 9 built-in speakers.
- **instruct** (`String`, optional, default ""): CustomVoice (1.7B) and VoiceDesign: how the voice should sound, for example "a calm older man, slow, warm".
- **temperature** (`Float`, default 0.9, advanced)
- **top_k** (`Int`, default 50, advanced)
- **top_p** (`Float`, default 1.0, advanced)
- **repetition_penalty** (`Float`, default 1.05, advanced)
- **subtalker_temperature** (`Float`, default 0.9, advanced): Temperature of the fine codebooks (codebooks 1 to 15).
- **subtalker_top_k** (`Int`, default 50, advanced)
- **subtalker_top_p** (`Float`, default 1.0, advanced)
- **greedy** (`Bool`, default false, advanced): No sampling: always the most likely token.
- **max_new_tokens** (`Int`, default 4096, advanced): Frames of speech, 12.5 per second (4096 is about 5.5 minutes).
- **text_mode** (`String`, default auto, advanced): text first: the whole text goes in before speech starts (CustomVoice and VoiceDesign default); text with speech: the text is fed in step by step (Base default).
- **stream** (`Bool`, default true, advanced): Play the speech in the Audio preview while it is made.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **audio** (`Audio`)

Node type `graft.tts@1.0/Qwen3TTSSpeak`, category `audio/speech`.
