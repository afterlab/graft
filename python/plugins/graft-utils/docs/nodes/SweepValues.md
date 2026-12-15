# Sweep values

Turn two comma-separated lists of numbers (the x and y axis of a sweep) into the lists a Map node needs: one entry per grid cell, row by row (every y with every x). `x`/`y` are the values as decimals, `x int`/`y int` as whole numbers, and the labels (one per axis value) and the column count go to XY grid. Leave y empty for a single row.

## Inputs

- **x values** (`String`, default 1, 2, 3): Numbers separated by commas.
- **y values** (`String`, default ""): Numbers separated by commas; empty = one row.
- **x name** (`String`, default ""): Put before each x label, for example cfg.
- **y name** (`String`, default "")

## Outputs

- **x** (`List<Float>`)
- **y** (`List<Float>`)
- **x int** (`List<Int>`)
- **y int** (`List<Int>`)
- **x labels** (`List<String>`)
- **y labels** (`List<String>`)
- **columns** (`Int`)
- **count** (`Int`)

Node type `graft.utils@1.0/SweepValues`, category `image/transform`.
