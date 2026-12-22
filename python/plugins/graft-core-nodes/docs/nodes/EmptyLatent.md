# Empty latent

A zero latent of the given size for text-to-image (or text-to-video for a video family: `frames`). A preset sets the size; `custom` uses width and height. Any size comes out exactly: one the family cannot sample directly (its sides are multiples of 8, 16 or 32) is sampled at the next valid size and the decoder crops it back.

## Inputs

- **arch** (`String`, default sdxl, advanced)
- **preset** (`String`, default 1024x1024): The largest size offered per family: 1920x1080 flux1, krea2 and anima; 2560x1440 moss, qwen_image21 and zimage; 3840x2160 h3_image; the others stop at about 1 megapixel. `custom` takes any size.
- **width** (`Int`, default 1024): Used by the custom preset.
- **height** (`Int`, default 1024)
- **batch** (`Int`, default 1)
- **frames** (`Int`, default 33, advanced): Video families: pixel frames (the family's frame rule, e.g. 4n+1, rounds them down).

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.1/EmptyLatent`, category `latent/empty`.
