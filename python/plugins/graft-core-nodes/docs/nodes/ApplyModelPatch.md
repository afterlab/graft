# Apply Model Patch

Attach a model patch file (from the model_patches folder: control-union patches, VACE, LLLite and other patch networks a plugin supports) to the model's patch points. The patch runs inside the network during sampling and is detached afterwards; chain several to stack them. The file's kind is detected unless given.

## Inputs

- **model** (`Model<A>`)
- **Model patch** (`ModelFile<model_patch>`)
- **strength** (`Float`, default 1.0): A factor on what the patch adds (1 = as trained, 0 = nothing).
- **kind** (`String`, default auto, advanced): auto detects the patch kind from the file.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/ApplyModelPatch`, category `loaders/patches`.
