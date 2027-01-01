# VoxCPM2 text to speech

Pack `graft.tts` (`python/plugins/graft-tts`), node **VoxCPM2 speak** (`VoxCPM2Speak`), category Audio > Speech. Arch id `voxcpm2` (a model
folder of kind `tts`). VoxCPM2 is OpenBMB's tokenizer-free speech model (2B): a MiniCPM-4 language model writes continuous speech latents
patch by patch, a small diffusion transformer draws each patch, and AudioVAE V2 turns them into 48 kHz sound. 30 languages and nine Chinese
dialects, no language setting. Code and weights are Apache-2.0; sources: `graft_tts/voxcpm/SOURCE.md`. Runs offline.

## Files

| Declared model | Kind | What it is |
|---|---|---|
| `voxcpm2` | `tts` (folder) | `config.json`, `model.safetensors` (4.6 GB, bf16), `audiovae.pth` (0.4 GB), `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json` |

Any folder whose `config.json` says `"architecture": "voxcpm2"` (with `model.safetensors` and `tokenizer.json`) is picked up as a `tts` model of
arch `voxcpm2`. `audiovae.pth` is a pickle: Graft reads it with `torch.load(weights_only=True)` and refuses it unless it holds tensors only
(an `audiovae.safetensors` beside it is read instead). The repository's `tokenization_voxcpm2.py` is code and is not downloaded; its splitting
of Chinese pieces into characters is done by Graft.

## Node

`VoxCPM2Speak(model, text, voice?, reference?, reference_text?, cfg, steps, stream, seed) -> audio`

- `audio` is 48 kHz mono (`[1, 1, samples]`), made 0.16 s (one patch) at a time.
- **Plain**: only `text`: the model picks a voice that fits the text.
- **Voice design**: describe the voice in `voice` ("a young woman, gentle and sweet voice", "raspy old man"); it goes in parentheses in front
  of the text, the authors' form (a description already in parentheses is kept as it is).
- **Clone**: wire a clip into `reference` (any rate and channel count; it is mixed to mono and resampled to 16 kHz). `voice` then steers the
  style ("slightly faster, cheerful tone") and the timbre stays the clip's.
- **Ultimate clone**: `reference` and its word-for-word transcript in `reference_text`: the clip is both the reference and the start the
  model continues (the authors' recommended setting for the closest voice); the clip's own sound is not in the output.
- `cfg` (default 2.0) is the guidance of the diffusion steps, `steps` (default 10) their number per patch.
- `stream` (on by default): the sound reaches the Audio preview while it is made, in pieces of 0.3 to 0.6 s; the pieces joined are the
  output, sample for sample. With `stream` off a run that does not stop by itself (6 patches per text token) is tried again with the next
  seed, up to three times, as the authors' `generate` does.
- Speech stops at the model's stop head, or at 6 patches per text token plus 10 (at most 4096 patches, about 11 minutes); text and reference
  together must leave room in the model's 8192 positions.
- bf16 on the GPU, float32 on the CPU; the AudioVAE always runs in float32.

## Templates and examples

- Template `voxcpm2-voice-design`: one sentence in a voice designed from a description, saved as FLAC.
- Example `python/plugins/graft-tts/examples/voxcpm2-clone.graft`: Kokoro speaks a 7 s reference line; VoxCPM2 clones it with a style
  description, and again with the transcript (ultimate cloning).

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: a name at the very start of the text chooses the voice (the sound goes to `reference`, its transcript to `reference_text` when that is empty) and is not spoken.

## Limits

- One text per call. Not ported: text normalisation and the ZipEnhancer denoiser (both off by default upstream), LoRA fine-tuning.
- Voice design and style results vary from seed to seed; the authors advise generating one to three times.

## Checked

Run offline on the real files in bf16 on a 24 GB card, through the worker:

- Template: Whisper large-v3 turbo reads the text back word for word; the voice is a woman's (median pitch 235 Hz); full 48 kHz bandwidth.
- One of the authors' demo-page prompts ("Raspy old man", "The world has changed, son. It ain't what it used to be."): read back word for
  word, median pitch 153 Hz, a rough, loud voice.
- Clone and ultimate clone of a Kokoro male voice (median pitch 118 Hz): both read back word for word, at 106 and 114 Hz.
- The streamed pieces joined are the output, sample for sample.
- Memory: about 5.8 GB of card memory at the peak.
