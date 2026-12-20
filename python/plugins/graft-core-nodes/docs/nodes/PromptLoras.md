# Prompt LoRAs

Applies the <lora:name:weight> tags of a prompt (also <lora:name:model_weight:clip_weight>) and outputs the prompt without them, for the text encoder. A tag names a file of LoRA files by its file name without the extension; Graft adds the files of the tags you type to that list. Each LoRA is applied like a Load LoRA node, in tag order.

## Inputs

- **model** (`Model<A>`)
- **Text encoder** (`Clip<A>`, optional): Leave empty to patch the model only.
- **Prompt** (`String`, default "")
- **LoRA files** (`List<ModelFile<lora>>`, optional)
- **apply** (`String`, default auto, advanced): auto merges into fp16 / bf16 weights and uses a side path on quantised ones; side_path never touches the base weights.

## Outputs

- **model** (`Model<A>`)
- **Text encoder** (`Clip<A>`)
- **Prompt** (`String`)

Node type `graft.core@1.0/PromptLoras`, category `loaders/lora`.
