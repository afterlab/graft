# SenseNova edit

Edit one picture, or make one from several, with an instruction, as the release does: each picture to at most 2048 x 2048 pixels (more than two share twice that), read through the model's vision embedding; the instruction may place them with <image> (else they come first, labelled Image-1:, Image-2:, ... when there are several). Guidance as released: cfg on the instruction and image_cfg on the pictures (4 and 1). The output keeps the first picture's aspect ratio at 2048 x 2048 pixels unless width and height are set.

## Inputs

- **model** (`Model<sensenova_u16>`)
- **image** (`Image`)
- **image_2** (`Image`, optional)
- **image_3** (`Image`, optional)
- **image_4** (`Image`, optional)
- **more_images** (`List<Image>`, optional, advanced): Pictures after the fourth.
- **instruction** (`String`, default "")
- **width** (`Int`, default 0, advanced): An exact width (with height; 0: from the first picture).
- **height** (`Int`, default 0, advanced): An exact height (with width).
- **steps** (`Int`, default 50): Denoising steps: 50 as released; 8 or 4 with the step LoRAs.
- **cfg** (`Float`, default 4.0): Guidance on the instruction (4 as released).
- **image_cfg** (`Float`, default 1.0, advanced): Guidance on the pictures (1 as released: the instruction's guidance alone).
- **shift** (`Float`, default 3.0, advanced): Timestep shift (the release's 3).
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/SenseNovaEdit`, category `image/sensenova`.
