# Random line from file

Pick one non-blank line of a text file. The same seed always gives the same line of the same file (Python's random.Random(seed).choice over the stripped, non-empty lines). Dynamic string takes the lines as text.

## Inputs

- **file** (`File<text/*>`)
- **seed** (`Seed`, default {"mode": "random", "value": 0})

## Outputs

- **random line** (`String`)

Node type `graft.utils@1.0/RandomLineFromFile`, category `text/select`.
