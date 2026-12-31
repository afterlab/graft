# Whisper speech to text and subtitles

Pack `graft.tts` (`python/plugins/graft-tts`), node **Whisper speech to text** (`WhisperTranscribe`, category Audio > Speech).
Arch id `whisper_stt` (a model folder of kind `stt`). The network is transformers' own Whisper code (no openai-whisper
package); the weights are OpenAI's Whisper large-v3 turbo (MIT). Runs offline.

## Files

| Declared model | Kind | What it is |
|---|---|---|
| `whisper-large-v3-turbo` | `stt` (folder) | Whisper large-v3 turbo in the transformers layout: `config.json`, `model.safetensors` (about 1.6 GB), the tokenizer and preprocessor JSON files |

Any Whisper folder in the transformers layout (with `config.json`, `model.safetensors`, `preprocessor_config.json` and
`tokenizer.json`) is picked up as an `stt` model of arch `whisper_stt`; the full large-v3 folder works the same way.

## Node

`WhisperTranscribe(model, audio, language, task, timestamps, max_chars, beams, batch_size) -> text, cues, segments, starts, ends`

- `audio` is any `Audio` value (one clip); it is mixed to mono and resampled to 16 kHz.
- `language`: `auto` (detected per 30 s window) or one of Whisper's 99 language codes. `task`: `transcribe`, or
  `translate` to English (the turbo model was not trained for translation; use the full large-v3 folder for it).
- `timestamps`: `segment` gives Whisper's own segments; `word` times every word and groups the words into cues that end at
  a sentence end, at a pause over one second or at `max_chars` (default 84; 0 = no limit).
- `beams` 1 (greedy, default) to 8; `batch_size` 30 s windows decoded together (default 8).
- fp16 on the GPU, fp32 on the CPU. Long audio is cut at quiet moments, so the progress bar advances and a cancel stops
  between pieces: `segment` decodes windows of at most 30 s (`batch_size` at a time, each window's own segments), `word`
  blocks of about 2 minutes.
- Outputs: `text` (all cues joined), `cues` (the JSON string the subtitle nodes read), and `segments`, `starts`, `ends`
  with one entry per cue for a Map node.

## Subtitles

`cues` feeds **Save subtitles** (`SaveSubtitles`, an `.srt` or `.vtt` file in the output folder) and **Add soft subtitles**
(`MuxSubtitles`, a subtitle track muxed into a video without re-encoding it), both in `graft.media`.

## Templates and examples

- Template `whisper-subtitles` and example `python/plugins/graft-tts/examples/whisper-subtitles.graft`: two lines
  of sample speech (from `examples/input/speech-two-lines.flac` in the template, spoken by Kokoro in the example), transcribed
  with word timestamps; the cues are saved as SRT. Pick your own audio, or wire it into the Whisper node.

## Limits

- One clip per call (a batch of several clips is refused).
- No speaker labels (diarization) and no voice activity model beyond the quiet-moment block cuts.

## Checked

Run offline on the real files: word timestamps give cues that follow the pauses of the audio; a 5 minute clip (312.8 s) shows its progress in 17 blocks
and gives 48 cues, the longest 8.0 s, none overlapping, with the text exact; Add soft subtitles gives an `mov_text` track (`eng`, default) that a player
shows. A run of the 5 minute clip takes about 9.5 s on a 24 GB card.

## Measured for 0.1.0

large-v3 turbo, 7.5 seconds of speech. What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory |
|---|---|---|---|
| [Whisper subtitles](../../assets/templates/whisper-subtitles.graft) | 7.5 s of sound | 3.2 s | – |
| [Whisper speech in, subtitle file out](../../python/plugins/graft-tts/examples/whisper-subtitles.graft) | 7.5 s of sound | 3.2 s | – |
