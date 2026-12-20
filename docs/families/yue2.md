# YuE2

Arch id `yue2`: lyrics and style tags to a song (48 kHz stereo, up to 6 minutes) through an ABC score that can be read
and edited. Code: `graft_music/yue2` in the music pack; sources and licences in `yue2/configs/yue2/SOURCE.md`
(multimodal-art-projection/YuE, Apache-2.0; the VAE's Oobleck code MIT).

## Files

| Model (placeholder names) | Kind | What it is |
|---|---|---|
| `YuE2-3B/` folder: `config.json` (`model_type` yue2), `model.safetensors` (bf16), `qwen.tiktoken` | `music_model` (folder) | the AR + NAR mixture of transformers: 28 layers, hidden 2048, 16 heads (8 key/value), vocabulary 184,704 |
| `YuE2-Vae/model.safetensors` (fp32) | `vae` | Oobleck VAE, strides 2 2 4 4 5 6 = 1920 samples per frame, 64 latent channels, 25 frames per second |

## Nodes

- `LoadYuE2`: the model folder and the VAE file; outputs `Model<yue2>` and `Vae<yue2>` (the VAE file also loads with
  Load VAE, and VAE encode / decode audio serve it).
- `YuE2Plan`: style tags, lyrics, score mode (`cot`: full = melody with chord symbols, melody = melody only, off = no
  score) and an optional ABC score (the score widget). With a score given it is used as it is; else the model writes one
  (ABC sampling: temperature 0.7, top-p 0.9, top-k 30, up to 4096 tokens). Outputs the plan and the score text.
- `YuE2Semantic`: the semantic codec tokens, 25 per second, until the model ends the song or `max_seconds` (default
  360). Defaults: temperature 1.0, top-p 0.95, top-k 100, repetition penalty 1.2 over the last 50 tokens, at least 200
  tokens; guidance 1.0 (1.01 with cot off) against the bare instruction (and the same score).
- `YuE2Synthesize`: flow matching from the tokens to VAE latents `[1, 64, frames]`, 32 midpoint steps by default, one
  AR prefill per context chunk.
- `YuE2Decode`: the latents to audio in exact 1024-frame tiles with a 16-frame halo (the same waveform as one pass).

## Limits

- No covers: SheetSage2 (audio to ABC) and MERT-v2 are not included, so a song starts from text and an optional score.
- The score must be ABC the model was trained on (two voices `Vocal` / `Ins`, chord symbols in quotes for full); an
  edited score is tokenized again (its ids may differ from the planner's own).
- The language model runs in bf16 on a GPU (about 7.3 GB of weights plus about 1 GB of key/value cache per guidance branch
  for a 6-minute song); the VAE always in fp32.
- Watermark: none upstream, none added.

## Checked with the real files

- Licence: the code is Apache-2.0, the YuE2 weights and VAE are CC BY-NC 4.0 (non-commercial use only).
- With the YuE repository's score (227 tokens) a song of 21.7 s ends where the model ends it (8 bars at 88 BPM); with no score it plans its own and runs
  to `max_seconds` (30 s). Both are 48 kHz stereo, take 8 to 16 s on a 24 GB card (peak 7.8 GB) and have no silence or band gaps. The song from the given score is
  a hot master (a true peak of +0.1 dBFS): listen for clipping. The scores the model wrote parse in the ABC viewer without errors.

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB |
|---|---|---|---|---|
| [YuE2 song](../../assets/templates/yue2-song.graft) | 21.7 s of sound | 7.4 s (1.2 s) | 7.4 GB | 10 s, 7.4 GB |
| [YuE2 song from a given score](../../python/plugins/graft-music/examples/yue2-song.graft) | 21.7 s of sound | 7.3 s (1.2 s) | 7.4 GB | 7.4 s, 7.4 GB |
