# Character

Read a character card: pick its character.json (a card is a folder with that file and its reference images). Gives the name, description, trigger words, the reference images (a list, and the first one on its own) and the card's LoRA file name with its strength. `prompt` is your own prompt (optional) with the trigger words and the description put in front, ready for a text encoder. Make cards with Save Character or by hand.

## Inputs

- **card** (`File<application/json>`): The card's character.json.
- **prompt** (`String`, optional, default ""): Your prompt; the character is added in front.

## Outputs

- **prompt** (`String`)
- **name** (`String`)
- **description** (`String`)
- **trigger_words** (`String`)
- **reference images** (`List<Image>`)
- **first reference** (`Image`)
- **LoRA file** (`String`)
- **LoRA strength** (`Float`)

Node type `graft.utils@1.0/Character`, category `text/character`.
