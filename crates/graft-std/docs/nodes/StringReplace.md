# String replace

Replaces `pattern` in the text. Literal by default; with `regex` on, the pattern is a regular expression and the replacement may use $1 or ${name} for captures ($$ writes a dollar sign). `count` limits the replacements (0 = all).

## Inputs

- **text** (`String`)
- **pattern** (`String`, default "")
- **ignore_case** (`Bool`, default false, advanced)
- **replacement** (`String`, default "")
- **regex** (`Bool`, default false)
- **count** (`Int`, default 0, advanced)

## Outputs

- **text** (`String`)

Node type `graft.std@1.0/StringReplace`, category `text/transform`.
