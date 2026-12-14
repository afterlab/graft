# FLUX 3 prompt upsampler

Expand a short request into the detailed caption FLUX 3 is trained on, with the FLUX 3 upsampler model (one greedy run). With reference pictures it writes the edit instruction from them (the same pictures, in the same order, as the edit's references); with a layout it writes the layout caption, every box cited as <id> and the box table appended, the given boxes kept exactly. Wire the result into Text encode (FLUX 3).

## Inputs

- **Upsampler** (`Opaque<graft.core.llm>`)
- **prompt** (`String`, default "")
- **images** (`Image`, optional): Reference pictures (each batch item one reference).
- **more_images** (`List<Image>`, optional, advanced): More references of other sizes, after images.
- **layout** (`String`, optional): Boxes from FLUX 3 layout box.
- **max_new_tokens** (`Int`, default 0, advanced): 0: the release's 3584.
- **system** (`String`, default "", advanced): The system prompt; empty reads the release's system_prompts.json beside the model.

## Outputs

- **prompt** (`String`)

Node type `graft.flux2@1.0/Flux3PromptUpsample`, category `text/llm`.
