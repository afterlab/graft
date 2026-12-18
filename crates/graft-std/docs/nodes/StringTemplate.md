# String template

Fills {0}, {1}… (or the names listed in `names`) of a template with the values; {{ and }} write braces.

## Inputs

- **template** (`String`)
- **values** (`String`): The first value is {0}, the next {1}; with **names** set each row shows its name. The "Add value" row under the last one adds another (a click, a wire dropped on it, or Alt+A with the node selected); the x on a row takes it out and the ones below move up. A value the template uses has to be set.
- **names** (`String`, default "", advanced): Comma-separated names for values.0, values.1, … so the template can say {subject}.

## Outputs

- **text** (`String`)

Node type `graft.std@1.0/StringTemplate`, category `text/combine`.
