# Check Sand3D program

Run a Sand3D program as Run Sand3D program does (the same confined process and limits) and say whether it builds its object, without failing the run when it does not: 'runs' is true for a program that builds and exports, false otherwise, and 'message' says what it built or why it failed (its line first). Wire 'runs' into a Retry node's accept to try another program until one runs, as the Dust templates do.

## Inputs

- **program** (`String`): The Sand3D program (Python). A Markdown code fence around it is left out.
- **form** (`String`, default auto): parts: the first function builds the object and is called; flat: the program builds at the top; auto: told from the program.
- **time limit (s)** (`Int`, default 240, advanced): Wall-clock seconds the program may run; CPU time is limited to 4 times that plus 10 s.
- **memory limit (MB)** (`Int`, default 6144, advanced): Memory the program's process may reserve.

## Outputs

- **runs** (`Bool`)
- **message** (`String`)

Node type `graft.sand3d@1.0/CheckSand3DProgram`, category `3d/sand3d`.
