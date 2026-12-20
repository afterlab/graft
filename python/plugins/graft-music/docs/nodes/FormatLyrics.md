# Format lyrics

Lyrics with section tags ([Verse], [Chorus], ...) on their own lines, rewritten for a music model: blank lines between sections, line breaks kept, tags in the model's form; empty lyrics become [Instrumental] for ACE-Step.

## Inputs

- **lyrics** (`String`, default "")
- **target** (`String`, default ace_step)

## Outputs

- **lyrics** (`String`)
- **sections** (`Int`)
- **warnings** (`String`)

Node type `graft.music@1.0/FormatLyrics`, category `music`.
