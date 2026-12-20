# Text encode (SD 1.5)

Encode a prompt with the SD 1.x text encoder (CLIP-L): (word:1.2) and [word] weights, BREAK, 75-token chunks. Clip skip comes from the text encoder input (Set CLIP last layer: -2 is clip skip 2). A negative prompt is a second encode.

## Inputs

- **Text encoder** (`Clip<sd15>`)
- **text** (`String`, default "")
- **weighting** (`String`, default comfy, advanced): comfy: z = empty + (z - empty) * w; a1111: z * w, rescaled to the unweighted mean.

## Outputs

- **conditioning** (`Conditioning<sd15>`)

Node type `graft.core@1.0/TextEncodeSD15`, category `conditioning/text-encode`.
