# Dynamic string

Pick one line of a multi-line list. The seed decides which: the same seed gives the same line, so the run is cached and reproducible. Use the seed widget's modes: fixed (always the same line), random (a new line each run) or increment (a different line on each run of the graph). Blank lines are ignored. Random line from file reads the lines from a file; Wildcard expands choices inside a prompt.

## Inputs

- **text list** (`String`, default ducks
dogs
cats
whales): One option per line.
- **seed** (`Seed`, default {"mode": "random", "value": 0})

## Outputs

- **selected string** (`String`)

Node type `graft.utils@1.0/DynamicString`, category `text/select`.
