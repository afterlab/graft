# MiniMax Music 3 generate

Generate a song's frames (25 per second) from a music description and lyrics: the global language model writes one semantic code per frame, the local one the seven residual codes; the song ends where the model ends it or at max seconds.

## Inputs

- **text encoder** (`Clip<minimax_music3>`)
- **caption** (`String`, default ""): The music description: genre, BPM, key, mood, vocals, instruments, arrangement (a structured caption: global metadata, vocal details, arrangement).
- **lyrics** (`String`, default ""): Lyrics with section tags such as [Verse] and [Chorus], each tag on its own line (text after a tag on its line is dropped). [Instrumental] sections are sung by nobody.
- **max_seconds** (`Float`, default 60.0): Longest song, in seconds (up to 6 minutes); the model may end it earlier.
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **guidance** (`Float`, default 1.5, advanced): Classifier-free guidance of the codes against the prompt with its words blanked (1.5 upstream).
- **top_k** (`Int`, default 50, advanced)

## Outputs

- **frames** (`Opaque<graft.music.minimax_music3_frames>`)
- **seconds** (`Float`)

Node type `graft.music@1.0/MiniMaxMusic3Generate`, category `music/minimax_music3`.
