# Text encode (SDXL)

Encode a prompt with both SDXL text encoders: (word:1.2) and [word] weights, BREAK, 75-token chunks, and the size / crop / target micro-conditioning. A negative prompt is a second encode.

## Inputs

- **Text encoder** (`Clip<sdxl>`)
- **text** (`String`, default "")
- **width** (`Int`, default 1024, advanced): Original image width the model is told about.
- **height** (`Int`, default 1024, advanced)
- **crop_w** (`Int`, default 0, advanced): Crop offset from the left.
- **crop_h** (`Int`, default 0, advanced): Crop offset from the top.
- **target_width** (`Int`, default 1024, advanced)
- **target_height** (`Int`, default 1024, advanced)
- **weighting** (`String`, default comfy, advanced): comfy: z = empty + (z - empty) * w; a1111: z * w, rescaled to the unweighted mean.

## Outputs

- **conditioning** (`Conditioning<sdxl>`)

Node type `graft.core@1.0/TextEncodeSDXL`, category `conditioning/text-encode`.
