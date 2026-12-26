# Write Sand3D program

Let Sandflow's Dust (loaded with Load LLM) write the Sand3D program for a Dust prompt; it shows on the node while it is written. The first attempt is greedy (the same program every run); attempt 1, 2 and 3 sample at temperature 0.2, 0.4 and 0.6 with the seed, as the card advises when a program does not run, and later ones stay at 0.6. In the templates a Retry node passes the attempt and keeps the first program that runs (Check Sand3D program); each attempt is in the run's log. Run the program with Run Sand3D program (graft.sand3d, confined).

## Inputs

- **Dust** (`Opaque<graft.core.llm>`)
- **prompt** (`String`): The prompt from Dust prompt.
- **views** (`List<Image>`, optional): The pictures from Dust prompt, one per placeholder of the prompt.
- **attempt** (`Int`, default 0): 0: greedy; 1, 2, 3: temperature 0.2, 0.4, 0.6 (a Retry node's attempt).
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}): Used when the attempt samples.
- **max_tokens** (`Int`, default 15000, advanced): The longest program, in tokens (the card's 15,000).

## Outputs

- **program** (`String`)
- **log** (`String`)

Node type `graft.core@1.0/WriteSand3DProgram`, category `3d/dust`.
