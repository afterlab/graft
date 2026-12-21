# Cohere speech to text

Transcribe speech with Cohere Transcribe 2.0 or its Nano (14 languages: Arabic, German, Greek, English, Spanish, French, Italian, Japanese, Korean, Dutch, Polish, Portuguese, Vietnamese, Chinese). Language auto detects it per piece of audio (under 4 s of audio, name the language instead). Mode verbatim keeps fillers and repetitions, clean removes them. Timestamps word times every word with the model's own alignment heads and groups the words into cues (a cue ends at a sentence end, at a pause over one second or at max_chars); none gives one cue per piece of audio of 14 to 30 s. Outputs are the Whisper node's: cues is the JSON string the subtitle nodes read; segments, starts and ends hold one entry per cue for a Map node. Runs offline.

## Inputs

- **model** (`ModelDir<stt>`)
- **audio** (`Audio`)
- **language** (`String`, default auto): Spoken language, or auto to detect it.
- **mode** (`String`, default verbatim): verbatim keeps disfluencies; clean removes them.
- **timestamps** (`String`, default word)
- **max_chars** (`Int`, default 84, advanced): Longest cue in characters when timestamps is word; 0 = no limit.
- **beams** (`Int`, default 1, advanced): Beam search width; 1 is greedy.
- **batch_size** (`Int`, default 8, advanced): Pieces of audio (up to 30 s each) decoded together.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **text** (`String`)
- **cues** (`String`)
- **segments** (`List<String>`)
- **starts** (`List<Float>`)
- **ends** (`List<Float>`)

Node type `graft.tts@1.0/CohereTranscribe`, category `audio/speech`.
