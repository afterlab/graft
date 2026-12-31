# Qwen3-TTS

Pack `graft.tts` (`python/plugins/graft-tts`), node **Qwen3-TTS speak** (`Qwen3TTSSpeak`), category Audio > Speech. Arch id `qwen3_tts` (kind `tts`,
folders). Sources and licence: `graft_tts/qwen3tts/SOURCE.md` (QwenLM/Qwen3-TTS, Apache-2.0).

## Files

| Declared model | Folder holds | Size |
|---|---|---|
| `qwen3-tts-0.6b-base` | talker + speaker encoder, tokenizer files, `speech_tokenizer/` | 2.5 GB |
| `qwen3-tts-0.6b-customvoice` | same, 9 speakers | 2.5 GB |
| `qwen3-tts-1.7b-base` | same, larger clone model | 4.5 GB |
| `qwen3-tts-1.7b-customvoice` | same, 9 speakers and an instruct line | 4.5 GB |
| `qwen3-tts-1.7b-voicedesign` | same, voice from a description | 4.5 GB |

The mode (Base, CustomVoice, VoiceDesign) is read from the folder's `config.json`. Only the 12 Hz models are supported.

## Node

`Qwen3TTSSpeak(model, text, language, reference?, reference_text?, x_vector_only, speaker, instruct, temperature, top_k, top_p, repetition_penalty, subtalker_*, greedy, max_new_tokens, text_mode, stream, seed) -> audio`

- `audio` is 24 kHz mono (`[1, 1, samples]`). Speech is made at 12.5 frames per second of 16 codebooks (one frame = 1920 samples).
- **Base**: connect `reference` (a clean clip of 3 s or more). With `reference_text` (what the clip says) the model continues the clip, which
  gives the closest voice; with `x_vector_only` only the speaker's timbre is kept and no transcript is needed.
- **CustomVoice**: pick a `speaker` (ryan, aiden, vivian, serena, uncle_fu, dylan, eric, ono_anna, sohee). The 1.7B model also reads `instruct`
  ("whisper softly", "excited and fast"); the 0.6B model ignores it.
- **VoiceDesign**: describe the voice in `instruct` ("a calm older man, slow, warm").
- `language`: auto, english, chinese, german, italian, portuguese, spanish, japanese, korean, french, russian.
- Streaming: with `stream` on, the decoded speech reaches the Audio preview while it is made; the final file replaces it.
- Weights run in bf16 (as shipped); the run is offline.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: a name at the very start of the text chooses the voice (the sound goes to `reference`, its transcript to `reference_text` when that is empty) and is not spoken.

## Limits

- Batch size one; text is spoken in one pass (very long text hits `max_new_tokens`, 4096 frames = about 5.5 minutes).
- The dialect speakers (Beijing, Sichuan) follow the checkpoint's own dialect table when it lists them.
- Resampling and mel filters come from Graft's dsp module, so a reference's conditioning differs from upstream by tiny amounts.

## Checked

Run offline with the shipped example: the 0.6B Base clone (also with `x_vector_only`), 1.7B CustomVoice (speaker `ryan`) and 1.7B VoiceDesign give 24 kHz mono
audio of 4.1 to 4.6 s, and Whisper reads each text back exactly. With `stream` on, three chunks reach the preview before the node ends. Speed after loading:
0.6B clone 13 to 27 frames per second, 1.7B 19 (12.5 frames make one second). The 0.6B CustomVoice and the 1.7B Base models were not run.

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 8 GB |
|---|---|---|---|---|
| [Qwen3-TTS speak in a cloned voice](../../assets/templates/qwen3-tts-clone.graft) | 3.4 s of sound | 7.4 s | 3.1 GB | 6.3 s, 3.1 GB |
| [Qwen3-TTS clone, custom voice and voice design](../../python/plugins/graft-tts/examples/qwen3-tts-voices.graft) | 4.6 s of sound | 9.6 s | 12.0 GB | – |
