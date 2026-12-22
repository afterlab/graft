# SenseNova text to image

A picture from a prompt with SenseNova U1.6, as the release makes it: its chat template and generation system message, thinking off, CFG against the empty prompt, the timestep shift and the noise scale of the picture's size, euler on the model's clean-picture prediction. Size by a pixel budget and an aspect ratio (4m at 9:16 as released) or exactly, 256x256 to 4096x4096 pixels in sides of 32. With a step LoRA (Load LoRA): its steps (8 or 4) and CFG 1.

## Inputs

- **model** (`Model<sensenova_u16>`)
- **prompt** (`String`, default "")
- **negative** (`String`, optional, default "", advanced): Takes the place of the empty prompt the release guides against.
- **bucket** (`String`, default 4m): Pixel budget: 1m to 16m (m = 1024 x 1024 pixels).
- **aspect_ratio** (`String`, default 9:16): Width:height, 1:3 to 3:1.
- **width** (`Int`, default 0, advanced): An exact width (with height; 0: from the bucket).
- **height** (`Int`, default 0, advanced): An exact height (with width; 0: from the bucket).
- **steps** (`Int`, default 50): Denoising steps: 50 as released; 8 or 4 with the step LoRAs.
- **cfg** (`Float`, default 4.0): Guidance (4 as released; 1 runs one pass a step).
- **shift** (`Float`, default 3.0, advanced): Timestep shift (the release's 3).
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/SenseNovaTextToImage`, category `image/sensenova`.
