# ACE-Step Generate

Generate music with ACE-Step 1.5. text2music from caption and lyrics (with the LM's audio codes when wired); cover re-sings the source's structure (strength: how long the source steers); repaint regenerates start..end of the source; lego writes one track over the source, extract pulls one track out, complete adds tracks (base / sft models). A reference audio sets the timbre.

## Inputs

- **model** (`Model<A>`)
- **Text encoder** (`Clip<A>`)
- **VAE** (`Vae<A>`)
- **task** (`String`, default text2music)
- **caption** (`String`, default "")
- **lyrics** (`String`, default ""): Section tags ([Verse], [Chorus]) on their own lines; [Instrumental] or empty for none.
- **bpm** (`Int`, default 0): Beats per minute, 30 to 300; 0 leaves it to the model.
- **keyscale** (`String`, default ""): Key and scale, e.g. "A minor" or "F# major"; empty leaves it to the model.
- **time_signature** (`String`, default auto): Beats per bar (2, 3, 4 or 6).
- **language** (`String`, default en): Language of the lyrics (unknown for instrumentals).
- **duration** (`Float`, default 30.0): Seconds, for text2music (a source sets the length otherwise).
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **steps** (`Int`, default 8): 8 for turbo (at most 20), 32 for base, 50 for sft.
- **shift** (`Float`, default 3.0): Flow time shift (3 as upstream).
- **guidance** (`Float`, default 7.0): base / sft only (turbo is CFG-distilled).
- **Source audio** (`Audio`, optional): cover, repaint, lego, extract and complete.
- **reference_audio** (`Audio`, optional): Timbre reference (30 s are taken from its front, middle and back).
- **codes** (`String`, default ""): 5 Hz audio codes (<|audio_code_N|> tokens) from ACE-Step plan or Audio to codes; with codes, text2music becomes a cover of them.
- **track** (`String`, default vocals): lego and extract: the track.
- **complete_tracks** (`String`, default ""): complete: track names to add, comma separated (e.g. drums, bass).
- **cover_strength** (`Float`, default 1.0): cover: the share of steps that follow the source.
- **cover_noise** (`Float`, default 0.0, advanced): cover: start from the noised source instead of pure noise (0 = pure noise).
- **repaint_start** (`Float`, default 0.0): Seconds; below 0 extends the start.
- **repaint_end** (`Float`, default -1.0): Seconds; -1 = end of the source, past it extends.
- **repaint_mode** (`String`, default balanced, advanced)
- **repaint_strength** (`Float`, default 0.5, advanced): balanced mode: 0 keeps most of the source.
- **chunk_mask_mode** (`String`, default auto, advanced): Kept for upstream parity: lego-trained sft models read it from the caption; other models ignore it.
- **guidance_mode** (`String`, default apg, advanced)
- **cfg_start** (`Float`, default 0.0, advanced)
- **cfg_end** (`Float`, default 1.0, advanced)
- **method** (`String`, default ode, advanced)
- **sampler** (`String`, default euler, advanced)
- **dcw** (`String`, default auto, advanced): Wavelet differential correction (auto: on for turbo, as upstream).
- **noise** (`String`, default graft, advanced): graft: CPU noise (same on any GPU). upstream: the noise ACE-Step's own pipeline draws for the seed.
- **batch** (`Int`, default 1, advanced)

## Outputs

- **audio** (`Audio`)
- **latent** (`Latent<A>`)

Node type `graft.music@1.0/AceStepGenerate`, category `music/ace_step`.
