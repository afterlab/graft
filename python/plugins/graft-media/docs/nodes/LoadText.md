# Load text

Read a text file (txt, md, json, csv) and/or pasted text. The text output is the file's text, then the pasted text after a newline; at least one of the two must be given. The lines output splits it into lines, dropping comment lines (starting with the comment prefix) and, when skip_empty is on, blank lines.

## Inputs

- **file** (`File<text/*>`, optional)
- **text** (`String`, optional): Pasted text, appended after the file's text.
- **skip_empty** (`Bool`, default true): Drop blank lines from the lines output.
- **comment_prefix** (`String`, default #): Lines starting with this are dropped from the lines output; empty keeps them.
- **encoding** (`String`, default auto, advanced)

## Outputs

- **text** (`String`)
- **lines** (`List<String>`)

Node type `graft.media@1.0/LoadText`, category `text/load`.
