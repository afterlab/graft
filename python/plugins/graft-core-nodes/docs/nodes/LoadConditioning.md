# Load conditioning

Load an encoded prompt from a safetensors file that holds one tensor named `conditioning` (1 x tokens x width), such as the Marigold v2 prompts for Qwen-Image-Edit 2509. The width says which model family it is for.

## Inputs

- **file** (`ModelFile<embedding>`)

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/LoadConditioning`, category `conditioning`.
