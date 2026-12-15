# Regex extract

Pulls `group` (0 = the whole match) out of the first match (`first`) and out of every match (`matches`).

## Inputs

- **text** (`String`)
- **pattern** (`String`, default "")
- **ignore_case** (`Bool`, default false, advanced)
- **group** (`Int`, default 0)

## Outputs

- **first** (`String`)
- **found** (`Bool`)
- **matches** (`List<String>`)

Node type `graft.std@1.0/RegexExtract`, category `text/transform`.
