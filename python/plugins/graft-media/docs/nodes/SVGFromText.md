# SVG from text

Make an SVG file of the first <svg>…</svg> in a text, as a language model writes it (code fences and prose around it are left out; the SVG namespace is added when it is missing).

## Inputs

- **text** (`String`): Text holding an <svg>…</svg>.

## Outputs

- **file** (`File<image/svg+xml>`)

Node type `graft.media@1.0/SVGFromText`, category `image/io`.
