# Cohere align text

Time a text you already have against its audio with Cohere Transcribe's alignment heads: every word gets a start and an end (10 ms steps), grouped into cues like the speech to text node. Words the audio does not reach, or that cannot be timed, are listed in unaligned (the text may not match the audio). Works on long audio. Language auto guesses Chinese and Japanese by script (their text is timed piece by piece, not word by word). Runs offline.

## Inputs

- **model** (`ModelDir<stt>`)
- **audio** (`Audio`)
- **text** (`String`, default ""): What is said, in the order it is said.
- **language** (`String`, default auto)
- **max_chars** (`Int`, default 84, advanced): Longest cue in characters; 0 = no limit.
- **batch_size** (`Int`, default 8, advanced): Pieces of audio (35 s each) run together.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **cues** (`String`)
- **segments** (`List<String>`)
- **starts** (`List<Float>`)
- **ends** (`List<Float>`)
- **unaligned** (`List<String>`)

Node type `graft.tts@1.0/CohereAlignText`, category `audio/speech`.
