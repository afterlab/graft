# Regex match

Tests the text against a regular expression. `groups` holds the whole first match, then its capture groups (empty for a group that did not take part); it is empty when nothing matches.

## Inputs

- **text** (`String`)
- **pattern** (`String`, default "")
- **ignore_case** (`Bool`, default false, advanced)

## Outputs

- **matched** (`Bool`)
- **groups** (`List<String>`)

Node type `graft.std@1.0/RegexMatch`, category `text/transform`.
