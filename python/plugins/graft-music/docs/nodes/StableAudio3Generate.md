# Stable Audio 3 generate

Generate audio with Stable Audio 3 from a prompt (T5Gemma). text2audio makes duration seconds from noise. audio2audio varies the source (init_noise_level: 1 = from scratch, small = close to the source). inpaint regenerates region_start..region_end of the source and keeps the rest; continue keeps the source and writes on to duration seconds. Distilled models: 8 steps, no guidance. Base models: about 50 steps with guidance (negative prompt optional).

## Inputs

- **model** (`Model<A>`)
- **Text encoder** (`Clip<A>`)
- **VAE** (`Vae<A>`)
- **prompt** (`String`, default "")
- **negative_prompt** (`String`, default "", advanced): Guided (base) models only; empty = unconditional.
- **mode** (`String`, default text2audio)
- **duration** (`Float`, default 10.0): Seconds (small models up to 120, medium up to 380). 0 = the source's length.
- **Source audio** (`Audio`, optional): audio2audio, inpaint and continue.
- **init_noise_level** (`Float`, default 0.8): audio2audio: how far the source is noised.
- **region_start** (`Float`, default 0.0): inpaint: start of the part to regenerate, seconds.
- **region_end** (`Float`, default 0.0): inpaint: end of that part (0 = to the end).
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **steps** (`Int`, default 0): 0 = 8 (distilled) or 50 (base).
- **cfg** (`Float`, default 0.0, advanced): 0 = 1 (distilled, off) or 5 (base).
- **logsnr_min** (`Float`, default -6.2, advanced)
- **logsnr_max** (`Float`, default 2.0, advanced)
- **batch** (`Int`, default 1, advanced)

## Outputs

- **audio** (`Audio`)
- **latent** (`Latent<A>`)

Node type `graft.music@1.0/StableAudio3Generate`, category `music/stable_audio3`.
