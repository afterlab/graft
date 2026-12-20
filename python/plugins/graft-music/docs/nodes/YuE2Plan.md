# YuE2 plan

Plan a song: from style tags and lyrics, write its ABC score (cot full: melody with chords; melody: melody only), or take the score given on the abc input. cot off plans no score.

## Inputs

- **model** (`Model<yue2>`)
- **style** (`String`, default ""): Style tags: genre, instruments, voice, mood, tempo.
- **lyrics** (`String`, default ""): Lyrics with section tags such as [Verse] and [Chorus].
- **score** (`String`, default full): full: a melody-and-chords ABC score first; melody: a melody-only score; off: no score.
- **abc** (`String`, optional, default ""): A score to use instead of planning one (needs cot full or melody).
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **temperature** (`Float`, default 0.7, advanced)
- **top_p** (`Float`, default 0.9, advanced)
- **top_k** (`Int`, default 30, advanced)
- **max_tokens** (`Int`, default 4096, advanced): Longest score the planner may write, in tokens.

## Outputs

- **plan** (`Opaque<graft.music.yue2_plan>`)
- **ABC** (`String`)

Node type `graft.music@1.0/YuE2Plan`, category `music/yue2`.
