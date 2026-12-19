# Merge checkpoints

Merge two checkpoints of the same family into a new safetensors file in `merges` inside the output folder (or the folder set on the node); `merges` is a model folder of Graft's own, so the file is in the loaders' pickers when the run ends. weighted: A * (1 - ratio) + B * ratio. add_difference: A + (B - C) * ratio, where C is the base B was trained from. Tensors are streamed one at a time, so large checkpoints need little memory. Checkpoints of other families (different keys or shapes) and of another prediction type (eps and v-pred; read from the v_pred marker, the metadata or a YAML beside the file, else SD 1.x and SDXL files count as eps) are refused. When the type cannot be read, the log says so. Quantised and pickled files are not merged.

## Inputs

- **Checkpoint A** (`ModelFile<checkpoint>`)
- **Checkpoint B** (`ModelFile<checkpoint>`)
- **Base C** (`ModelFile<checkpoint>`, optional): add_difference only: the base model B was fine-tuned from.
- **mode** (`String`, default weighted)
- **ratio** (`Float`, default 0.5): weighted: share of B (0 to 1). add_difference: multiplier of B - C (0 to 2).
- **filename_prefix** (`String`, default merge): Name of the saved file (`_NNNNN` is added); may name a sub-folder.
- **folder** (`String`, default ""): Where to save. Empty: `merges` in the outputs folder (the project's, else the one in Preferences). A relative folder is inside the outputs folder, and a missing one is made.
- **store** (`String`, default keep): How floats are stored: keep = as in checkpoint A, fp16 / bf16 / fp32, or fp8 (large linear weights as scaled fp8 with seeded stochastic rounding, the rest in 16 bit).
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}, advanced): Seeds fp8 stochastic rounding.

## Outputs

- **file** (`File<application/octet-stream>`)
- **report** (`String`)

Node type `graft.utils@1.1/MergeCheckpoints`, category `models/merge`.
