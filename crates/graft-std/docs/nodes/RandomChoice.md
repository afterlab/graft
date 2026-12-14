# Random choice

Picks entries from a bank given as text and/or as a file (one entry per line; entries separated by --- may span lines).

## Inputs

- **bank** (`String`, optional)
- **bank_file** (`File<text/plain>`, optional)
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **count** (`Int`, default 1)
- **unique** (`Bool`, default false)

## Outputs

- **choice** (`String`)
- **choices** (`List<String>`)

Node type `graft.std@1.0/RandomChoice`, category `text/select`.
