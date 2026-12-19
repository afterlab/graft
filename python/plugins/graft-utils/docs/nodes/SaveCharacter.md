# Save character

Write a character card: a folder named after the character inside `folder`, holding character.json and the reference images as PNG files. Saving again under the same name replaces its card and images (in a folder set here, only those Graft wrote). Pick the resulting character.json in a Character node.

## Inputs

- **folder** (`String`, default ""): The folder that holds your character cards. Empty: the outputs folder. A relative folder is inside it, and a missing one is made.
- **name** (`String`, default "")
- **description** (`String`, default "")
- **trigger words** (`String`, default ""): Separated by commas or new lines.
- **lora** (`String`, default ""): File name of the character's LoRA (leave empty for none).
- **LoRA strength** (`Float`, default 1.0)
- **reference images** (`Image`, optional)

## Outputs

- **card** (`File<application/json>`)

Node type `graft.utils@1.0/SaveCharacter`, category `text/character`.
