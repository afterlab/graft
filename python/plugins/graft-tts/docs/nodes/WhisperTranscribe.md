# Whisper speech to text

Transcribe speech with Whisper (large-v3-turbo files). Timestamps: segment gives Whisper's own segments, word times every word and groups the words into cues (a cue ends at a sentence end, at a pause over one second or at max_chars). cues is the JSON string the subtitle nodes read (Save subtitles, Add soft subtitles); segments, starts and ends hold one entry per cue for a Map node. Language auto detects it per 30 s window; translate renders speech in another language as English (the turbo model was not trained for it; use the full large-v3 files for translation). Runs offline.

## Inputs

- **model** (`ModelDir<stt>`)
- **audio** (`Audio`)
- **language** (`String`, default auto): Spoken language, or auto to detect it.
- **task** (`String`, default transcribe)
- **timestamps** (`String`, default segment)
- **max_chars** (`Int`, default 84, advanced): Longest cue in characters when timestamps is word; 0 = no limit.
- **beams** (`Int`, default 1, advanced): Beam search width; 1 is greedy.
- **batch_size** (`Int`, default 8, advanced): 30 s windows decoded together.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **text** (`String`)
- **cues** (`String`)
- **segments** (`List<String>`)
- **starts** (`List<Float>`)
- **ends** (`List<Float>`)

Node type `graft.tts@1.0/WhisperTranscribe`, category `audio/speech`.
