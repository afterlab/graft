# String template

Fills {0}, {1}… (or the names listed in `names`) of a template with the values; {{ and }} write braces.

## Inputs

- **template** (`String`)
- **values** (`String`)
- **names** (`String`, default "", advanced): Comma-separated names for values.0, values.1, … so the template can say {subject}.

## Outputs

- **text** (`String`)

Node type `graft.std@1.0/StringTemplate`, category `text/combine`.
