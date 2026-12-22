# SANA-Video prompt

Write SANA-Video 2.5's three sections from parts: shots (one paragraph each: style, framing, subjects, action, camera; cuts at even times over the clip), the speakers' voices (one a line: S1, S2, ...), the spoken lines ('[shot] S<n>[ (Language)]: words'), the soundscape and the music (empty: N/A). Wire it into Text encode (SANA-Video 2.5).

## Inputs

- **shots** (`String`, default ""): One shot a paragraph (a blank line between).
- **speakers** (`String`, default ""): The voice of S1 on the first line, S2 on the second, ...
- **lines** (`String`, default ""): Spoken lines: '[shot] S<n>[ (Language)]: words'.
- **soundscape** (`String`, default ""): Ambient and physical sounds.
- **music** (`String`, default ""): Background score the characters cannot hear (empty: none).
- **seconds** (`Int`, default 5): The clip's length (the times of the cuts).

## Outputs

- **text** (`String`)

Node type `graft.ltx@1.0/SanaVideoPrompt`, category `text/combine`.
