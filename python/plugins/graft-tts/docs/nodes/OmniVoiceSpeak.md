# OmniVoice speak

Speak text with OmniVoice, which knows more than 600 languages. With nothing else wired it picks a voice that fits; voice attributes ("female, young adult, british accent") design one. A reference clip with its transcript clones its voice. Marks such as [laughter] or [sigh] in the text are spoken as sounds; pinyin with tone digits (ZHE2 SHI4) and CMU phonemes in brackets ([B EY1 S]) fix a pronunciation. The weights are for non-commercial use (CC-BY-NC). Runs offline.

## Inputs

- **model** (`ModelDir<tts>`)
- **text** (`String`, default "")
- **language** (`String`, optional, default ""): A language name (German) or id (de). Empty: the model decides; naming the language is a little better.
- **voice** (`String`, optional, default ""): Voice attributes, comma separated, at most one of each kind: male or female; child, teenager, young adult, middle-aged, elderly; very low, low, moderate, high or very high pitch; whisper; an accent (british accent, indian accent ...) or a Chinese dialect (四川话 ...).
- **reference** (`Audio`, optional): A clip of the voice to clone: 3 to 10 seconds of clean speech.
- **reference_text** (`String`, optional, default ""): What the reference clip says, word for word (a Whisper node can write it).
- **steps** (`Int`, default 32): Decoding steps: more is a little cleaner and slower; 16 is fast.
- **guidance** (`Float`, default 2.0): How firmly the text is followed (0 switches the comparison pass off).
- **speed** (`Float`, default 1.0): Above 1 shortens the speech, below 1 lengthens it.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **audio** (`Audio`)

Node type `graft.tts@1.0/OmniVoiceSpeak`, category `audio/speech`.
