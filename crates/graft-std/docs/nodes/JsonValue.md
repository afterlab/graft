# JSON value

Reads one value out of JSON text by its path: data.0.url is the url of the first item of data. Text comes out as it is, anything else as JSON; found is false when the path leads nowhere.

## Inputs

- **text** (`String`): JSON, such as HTTP request's text.
- **path** (`String`, default ""): Keys and list positions joined by dots (data.0.url); empty: the whole text.

## Outputs

- **text** (`String`)
- **found** (`Bool`)

Text that is not JSON stops the run with the parser's message.

Node type `graft.std@1.0/JsonValue`, category `publish`.
