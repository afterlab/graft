# ACE Flash check score

Check an ABC score the way ACE Flash reads it: a K: header, complete bars (an unfinished last bar is cut), balanced chord quotes; outputs the score as the model will follow it and its key, metre and tempo.

## Inputs

- **score** (`String`, default "")

## Outputs

- **score** (`String`)
- **ok** (`Bool`)
- **report** (`String`)

Node type `graft.music@1.0/AceFlashCheckScore`, category `music/ace-flash`.
