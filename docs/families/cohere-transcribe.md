# Cohere Transcribe 2.0 speech to text and text alignment

Pack `graft.tts` (`python/plugins/graft-tts`), nodes **Cohere speech to text** (`CohereTranscribe`) and **Cohere align text**
(`CohereAlignText`), category Audio > Speech. Arch id `cohere_stt` (a model folder of kind `stt`, beside Whisper's). The network, the
feature extractor, the tokenizers and the word timing are transformers' own Cohere code (`cohere_asr_v2`); the weights are Cohere's
Transcribe 2.0 (2B) and Nano (450M), both Apache-2.0 and not gated. Runs offline.

## Files

| Declared model | Kind | What it is |
|---|---|---|
| `cohere-transcribe-2.0` | `stt` (folder) | the 2B model in the transformers layout: `config.json`, `model.safetensors` (4.3 GB, bf16), tokenizer, processor and chat-template files, `alignment_tokenizer/` |
| `cohere-transcribe-2.0-nano` | `stt` (folder) | the same for Nano (0.9 GB): the same 14 languages and features, smaller |

Any folder whose `config.json` says `model_type: cohere_asr_v2` (with the files above) is picked up as an `stt` model of arch `cohere_stt`.
A Whisper folder is still a `whisper_stt` model; the two rules do not overlap. The repositories' `fp8_scales.safetensors` is for another
inference engine and is not used.

## Cohere speech to text

`CohereTranscribe(model, audio, language, mode, timestamps, max_chars, beams, batch_size) -> text, cues, segments, starts, ends`

- `audio` is any `Audio` value (one clip), mixed to mono and resampled to 16 kHz.
- `language`: `auto` (the model detects it) or one of Arabic, German, Greek, English, Spanish, French, Italian, Japanese, Korean, Dutch, Polish,
  Portuguese, Vietnamese, Chinese (`ar de el en es fr it ja ko nl pl pt vi zh`). Under 4 s of audio the detection is weak, so the node asks for
  a language there (the model card's advice).
- `mode`: `verbatim` keeps fillers and repetitions, `clean` removes them.
- `timestamps`: `word` times every word at 10 ms from the model's two alignment heads and groups the words into cues that end at a sentence
  end, at a pause over one second or at `max_chars` (default 84; 0 = no limit); each cue keeps its words. `none` gives one cue per piece of
  audio (14 to 30 s long) with the piece's start and end.
- Chinese and Japanese are timed token by token, not word by word; a character that the timing head has no class for, and punctuation, stay in
  the text and are timed with the token before them. Cues of these languages are written without spaces.
- `beams` 1 (greedy, default) to 8; `batch_size` pieces of audio decoded together (default 8). bf16 on the GPU, fp32 on the CPU.
- Long audio is cut at quiet moments into pieces of at most 30 s (the model takes 35 s); the progress bar advances per group of pieces and a
  cancel stops before the next group. A piece's language is detected on its own with `auto`: name the language for audio that is one language.
- Outputs are Whisper's: `text` (all cues joined), `cues` (the JSON string the subtitle nodes read), and `segments`, `starts`, `ends` with one
  entry per cue for a Map node.

## Cohere align text

`CohereAlignText(model, audio, text, language, max_chars, batch_size) -> cues, segments, starts, ends, unaligned`

Times a text you already have against its audio, for lyrics or a script: the same heads, but the words are the ones you give. Long audio is cut
by the model's processor into overlapping chunks of 35 s and the text is aligned across all of them. A word that has no label in the timing
head (punctuation on its own) stays in the text without a time of its own. Words the audio does not hold, or that cannot be timed, come out in
`unaligned` and are not in the cues; a text that is longer than the audio can hold gets fitted into the end, so check `unaligned` and the last
cues when the text may not match the audio.

## Subtitles

`cues` feeds **Save subtitles** and **Add soft subtitles** (`graft.media`), as for Whisper.

## Templates and examples

- Template `cohere-transcribe-subtitles`: Kokoro speaks two lines as sample speech, Cohere transcribes them with word timestamps, the cues are
  saved as SRT next to the FLAC. Wire your own audio (Audio from file) into the Cohere node instead.
- Example `python/plugins/graft-tts/examples/cohere-align-lyrics.graft`: two lyric lines, spoken by Kokoro as stand-in audio, timed with
  Cohere align text and saved as SRT. Wire a song in for real lyrics.

## Limits

- One clip per call (a batch of several clips is refused). No speaker labels.
- Word timing was evaluated by Cohere on English, French and Dutch only.

## Checked

Run offline on the real files, 2B model in bf16 on a 24 GB card. The 28 test clips that Cohere publishes (two per language, 488 s) against the
transcripts and word times published with them (transformers, float32):

- Verbatim and clean: 51 of 56 transcripts are identical to the published ones, letter for letter. The other five differ in a comma, a capital letter
  or a katakana word (greedy decoding in bf16 against the published float32); in float32 on the same clips all of them are identical, and so are the
  word times (every start and end equal to the 10 ms).
- Word times: the mean difference to the published ones is under 1 ms; the largest is 0.4 s on one Chinese token (bf16).
- A text aligned across 3 chunks of a 73 s file of those clips (the published transcripts as the text) gives 124 of 124 words, none unaligned,
  within 5 ms of the published times on average (0.11 s at most, once).
- Nano on the same clips (outside Chinese and Japanese): about 4 % of the words differ from the 2B model's published transcripts, on average.
- Template: the Kokoro sample speech comes back with every word timed (two cues); the model hears "Graph" for Kokoro's "Graft".
- Memory: about 5 GB of card memory for the 2B model on short clips, about 1.6 GB for Nano.
