# ACE Music V1 Flash

Arch ids `ace_flash` (the DiT and the audio decoder) and `ace_flash_lm` (the looped language model). Code:
`python/plugins/graft-music/src/graft_music/ace_flash`; sources and licences in `ace_flash/configs/SOURCE.md`
(Apache-2.0 code; the weights are under the ACE Music V1 Flash Community License). Example:
`python/plugins/graft-music/examples/ace-flash-streamed-song.graft`; template: `assets/templates/ace-flash-song.graft`.

## Files

The release folders, as published:

| Folder or file | Kind / arch | Loader node |
|---|---|---|
| `lm/` (bf16, 3.9 GB), `lm-int8/`, `lm-int4/`, `lm-fp8/`, `lm-mxfp8/`: `model.safetensors`, `tokenizer.json`, `loop/weights.safetensors` | `llm` / `ace_flash_lm` | Load ACE Flash language model |
| `dit/`: `weights.safetensors` (2B flow DiT, caption and lyrics encoders, silence latents), `config.json`, `tokenizer/` | `diffusion_model` / `ace_flash` | Load ACE Flash model |
| `decoder/weights.safetensors` (spectral decoder, 48 kHz stereo) | `vae` / `ace_flash` | Load ACE Flash decoder |

- The language model is Qwen3.5-2B looped: 24 stored layers run as 32 (8 prelude, layers 8 to 15 twice, 8 coda; loop
  depth 1, 2 or 3 on the loader), with a learned injection in front of every pass over the core. Three of four layers
  are gated linear attention: Graft uses the fla kernels when transformers finds them, else the PyTorch recurrent form
  (the worker log says which).
- The quantised folders are compressed-tensors layouts: int8 (symmetric) and int4 (asymmetric) pack-quantized with
  group 32, fp8 with per-channel scales and mxfp8 with E8M0 block scales. Their linears run through Graft's quant
  layers, dequantised per call.
- The DSpark draft model (`drafter/`) is not used.

## Nodes

- **ACE Flash generate**: the language model writes a plan (BPM, key, time signature, length, language; what you set
  is kept), an optional ABC score (or uses the one you give), then 25 music tokens per second. The DiT renders 30.72 s
  windows while the tokens arrive: the first covers frames 0 to 256, each next one starts 256 frames back and adds 512,
  with 16 frames of the overlap re-rendered and blended (redo 12, 16 or 32). Each window's finished audio goes to the
  preview as it is ready (streaming on); off, the song is rendered in one DiT pass at the end. Duration 0 lets the
  plan choose (30 to 600 s). Defaults are upstream's: midpoint sampler at 16 steps (32 DiT evaluations per window;
  euler and ab3 take one or three per step), music sampling temperature 1.0, top-k 100, top-p 0.95, repetition
  penalty 1.2 over the last 50 tokens; score temperature 0.7. Outputs the audio, the score, the plan, the song (to
  render again) and the 128-channel, 25 fps latent.
- **ACE Flash render**: renders a song's tokens again with another seed, sampler or step count.
- **ACE Flash Check Score**: parses an ABC score (key header, complete bars, balanced chord quotes) and reports what is
  wrong.

Seeds: token sampling draws on a CPU generator (the same tokens on any GPU); the DiT noise is upstream's counter-based
noise, the same for every window of a seed.

## Checks

`python -m graft_core_dev.check_family ace_flash` (tiny files, streamed and whole-song chains, an int4 folder, dry
loads of the published headers) and `dev/graft_music_dev/families/ace_flash_oracle.py` (the tiny files against the
official PyTorch backend on CPU: language-model logits at loop depths 1 to 3, sampling, the DiT windows with every
sampler, the decoder, the timeline, and the quantised layouts against compressed-tensors).

Watermark: none upstream, none added.

## Checked with the real files

A 60 s song with a plan (120 BPM, A minor, 4/4) and a score runs in 48 s (peak 12.1 GB on the card), offline. Streaming works: audio chunks of
20.48 s, 20.48 s and 18.5 s reach the preview as each window finishes, the first 25.9 s after the start, and there is no step at 10.24, 20.48, 30.72,
40.96 or 51.2 s. Check Score reports "ok: keyscale A minor, timesignature 4, bpm 120". A re-render with another seed takes 4.7 s and keeps length and tempo.
The fla kernels were not installed, so the gated linear attention ran in its PyTorch form. The quantised language-model folders were not run.

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory |
|---|---|---|---|
| [ACE Music V1 Flash song](../../assets/templates/ace-flash-song.graft) | 135.0 s of sound | 91 s | 11.9 GB |
| [ACE Music V1 Flash streamed song with a score, then a re-render](../../python/plugins/graft-music/examples/ace-flash-streamed-song.graft) | 59.5 s of sound | 45 s | 11.8 GB |
