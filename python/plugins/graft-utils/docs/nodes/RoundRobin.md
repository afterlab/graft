# Round robin

Walk through a list, giving every item the same number of runs before moving to the next. Graft runs are cached and deterministic, so the position is not kept in a hidden counter: it is the seed's value. Set the seed to increment mode starting at 0 and the item advances with every run of the graph (run n gives item (n // images_per_item) mod item count, and wraps around after the last item); fixed mode pins one position. batch_count_needed is items x images_per_item, the number of runs for one full pass.

## Inputs

- **text list** (`String`, default Item A
Item B
Item C): One item per line.
- **images per item** (`Int`, default 32)
- **position** (`Seed`, default {"mode": "increment", "value": 0}): Run counter. Use increment mode so every run takes the next step.

## Outputs

- **selected item** (`String`)
- **progress info** (`String`)
- **batch count needed** (`Int`)

Node type `graft.utils@1.0/RoundRobin`, category `text/select`.
