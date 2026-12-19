# ACE Flash Render

Render a song's music tokens again with the DiT and the decoder (another seed, sampler or number of steps), without the language model.

## Inputs

- **DiT** (`Model<A>`)
- **Decoder** (`Vae<A>`)
- **song** (`Opaque<graft.music.ace_flash_song>`)
- **seed** (`Seed`, default {"mode": "fixed", "value": 0})
- **steps** (`Int`, default 16): Solver intervals per window (16 as upstream; midpoint runs two network passes per interval).
- **sampler** (`String`, default midpoint, advanced)
- **redo** (`String`, default 16, advanced): Frames of the previous window's overlap rendered again and blended at each seam.
- **streaming** (`Bool`, default true, advanced): Render 30.72 s windows while the tokens arrive and play them as they are ready; off renders the whole song in one DiT pass after the last token.

## Outputs

- **audio** (`Audio`)
- **latent** (`Latent<A>`)

Node type `graft.music@1.0/AceFlashRender`, category `music/ace_flash`.
