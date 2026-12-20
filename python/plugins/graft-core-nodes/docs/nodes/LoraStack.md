# LoRA stack

Several LoRAs on one node: add, remove and reorder rows, each with an on switch and its own model and text encoder strengths. Applied in row order exactly like a chain of Load LoRA nodes (every family and LoRA format Load LoRA takes); a row that is off, or has both strengths at 0, changes nothing. Trigger words lists the trigger words of the LoRAs applied (from their sidecar files and file metadata). In a hand-written graph, list the files in loras (in row order) and give rows as a JSON list of {lora, on, model_strength, clip_strength} objects.

## Inputs

- **model** (`Model<A>`)
- **Text encoder** (`Clip<A>`, optional): Leave empty to patch the model only.
- **LoRAs** (`String`, default [])
- **LoRA files** (`List<ModelFile<lora>>`, optional, advanced): The files of the rows that name a LoRA, in row order (Graft keeps this in step with rows).
- **apply** (`String`, default auto, advanced): auto merges into fp16 / bf16 weights and uses a side path on quantised ones; side_path never touches the base weights.

## Outputs

- **model** (`Model<A>`)
- **Text encoder** (`Clip<A>`)
- **Trigger words** (`List<String>`)

Node type `graft.core@1.0/LoraStack`, category `loaders/lora`.
