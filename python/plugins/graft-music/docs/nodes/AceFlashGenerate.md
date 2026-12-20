# ACE Flash generate

A whole song with ACE Music V1 Flash (up to 10 minutes of 48 kHz stereo). The language model writes a plan (tempo, key, metre, length), an optional ABC score, then 25 music tokens per second; the DiT and the decoder render 30.72 s windows as soon as their tokens exist and the preview plays them while the rest is written. A score on the score input is followed instead of writing one (an edited score, or a cover's).

## Inputs

- **LM** (`Model<ace_flash_lm>`)
- **DiT** (`Model<A>`)
- **Decoder** (`Vae<A>`)
- **caption** (`String`, default ""): The description of the song (genre, mood, voice, instruments).
- **lyrics** (`String`, default ""): Section tags ([Verse], [Chorus]) on their own lines; empty or [Instrumental] for none.
- **write_score** (`Bool`, default true): Let the model write an ABC melody-and-chords score before the music.
- **score** (`String`, optional, default ""): An ABC score to follow (K: header and at least one complete bar); its key, metre and tempo fill the plan.
- **bpm** (`Int`, default 0): 0 leaves the tempo to the model.
- **keyscale** (`String`, default ""): e.g. "A minor"; empty leaves it to the model.
- **time_signature** (`String`, default auto)
- **duration** (`Float`, default 0.0): Seconds; 0 lets the model plan the length (30 s at least).
- **max_duration** (`Float`, default 600.0, advanced): Ceiling of a planned length.
- **language** (`String`, default en, advanced): The lyrics' language when the plan names none (for the DiT's language line).
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **steps** (`Int`, default 16): Solver intervals per window (16 as upstream; midpoint runs two network passes per interval).
- **sampler** (`String`, default midpoint, advanced)
- **redo** (`String`, default 16, advanced): Frames of the previous window's overlap rendered again and blended at each seam.
- **streaming** (`Bool`, default true, advanced): Render 30.72 s windows while the tokens arrive and play them as they are ready; off renders the whole song in one DiT pass after the last token.
- **music_temperature** (`Float`, default 1.0, advanced)
- **music_top_k** (`Int`, default 100, advanced)
- **music_top_p** (`Float`, default 0.95, advanced)
- **music_penalty** (`Float`, default 1.2, advanced): Window repetition penalty over the last music_window tokens.
- **music_window** (`Int`, default 50, advanced)
- **score_temperature** (`Float`, default 0.7, advanced)
- **plan_temperature** (`Float`, default 1.0, advanced)

## Outputs

- **audio** (`Audio`)
- **ABC** (`String`)
- **plan** (`String`)
- **song** (`Opaque<graft.music.ace_flash_song>`)
- **latent** (`Latent<A>`)

Node type `graft.music@1.0/AceFlashGenerate`, category `music/ace-flash`.
