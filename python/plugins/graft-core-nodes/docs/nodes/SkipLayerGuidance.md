# SLG (skip layer guidance)

Within a window of the schedule, one more conditional pass without some layers; the result is pushed away from it. Layers are skipped whole on networks that take a skip list, else their attention is skipped.

## Inputs

- **model** (`Model<A>`)
- **layers** (`String`, default 7,8,9): Comma list of layer indexes (negative: from the end).
- **scale** (`Float`, default 3.0)
- **start_percent** (`Float`, default 0.01): Start of the window (fraction of the schedule).
- **end_percent** (`Float`, default 0.15): End of the window.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.1/SkipLayerGuidance`, category `sampling/guidance`.
