# Style preset

Wrap a prompt in a named style (a template with a negative prompt). The styles are the JSON files in the pack's data/styles folder. Your own negative prompt, if given, is placed before the style's.

## Inputs

- **prompt** (`String`, default "")
- **style** (`String`, default photographic)
- **negative** (`String`, optional, default ""): Added before the style's negative prompt.

## Outputs

- **positive** (`String`)
- **negative** (`String`)

Node type `graft.utils@1.0/StylePreset`, category `text/select`.
