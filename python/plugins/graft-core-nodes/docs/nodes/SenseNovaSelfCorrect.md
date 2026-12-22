# SenseNova self-correct

The release's self-correction: the model makes a first picture from the prompt (or takes the one given), writes a critique of it with its language head (thinking off, greedy), then makes the revision from the prompt and the first picture. Returns both pictures and the critique. Without a picture the size comes from the bucket and the aspect ratio (4m at 9:16 as released); with one, from that picture (about 2 megapixels).

## Inputs

- **model** (`Model<sensenova_u16>`)
- **prompt** (`String`, default "")
- **image** (`Image`, optional): A first picture to correct (else the model makes it).
- **bucket** (`String`, default 4m): Pixel budget: 1m to 16m (m = 1024 x 1024 pixels).
- **aspect_ratio** (`String`, default 9:16): Width:height, 1:3 to 3:1.
- **width** (`Int`, default 0, advanced): An exact width (with height; 0: from the bucket).
- **height** (`Int`, default 0, advanced): An exact height (with width; 0: from the bucket).
- **steps** (`Int`, default 50): Denoising steps: 50 as released; 8 or 4 with the step LoRAs.
- **cfg** (`Float`, default 4.0): Guidance (4 as released).
- **image_cfg** (`Float`, default 1.0, advanced): Guidance on the pictures (1 as released).
- **shift** (`Float`, default 3.0, advanced): Timestep shift (the release's 3).
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **max_new_tokens** (`Int`, default 8192, advanced): At most this much text.

## Outputs

- **First picture** (`Image`)
- **critique** (`String`)
- **Revised picture** (`Image`)

Node type `graft.core@1.0/SenseNovaSelfCorrect`, category `image/sensenova`.
