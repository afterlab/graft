# TaoMate RefVSR upscale video

Upscale a clip x2, x3 or x4 with TaoMate-RefVSR: the clip goes to 24 fps, its H3 latent is enlarged by the paired upsampler, noised to sigma 0.5 and denoised in two Euler steps on the Ref2VA model with the prompt, up to four reference pictures (Picture 1 to 4, in the prompt's order) and an optional HD opening frame (a sharp version of the first frame, with the same framing). Describe the clip and what each picture shows; the clip's sound is kept. A clip the card cannot take at once runs in overlapping windows (the release denoises the whole clip). Weights: MiniMax H3 Community License (not for the EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue) and the release's notice: for academic research and demonstration, no commercial use.

## Inputs

- **model** (`Model<h3>`): The Ref2VA model from Load TaoMate RefVSR.
- **TaoMate** (`Model<taomate_refvsr>`)
- **Text encoder** (`Clip<h3>`)
- **Video VAE** (`Vae<h3>`)
- **Audio VAE** (`Vae<h3>`)
- **video** (`Video`)
- **text** (`String`, default ""): What the clip shows, and which detail each picture gives (<Picture 1>, <Picture 2>, ...).
- **Picture 1** (`Image`, optional): Reference <Picture 1> (empty slots are skipped).
- **Picture 2** (`Image`, optional): Reference <Picture 2> (empty slots are skipped).
- **Picture 3** (`Image`, optional): Reference <Picture 3> (empty slots are skipped).
- **Picture 4** (`Image`, optional): Reference <Picture 4> (empty slots are skipped).
- **HD opening frame** (`Image`, optional): A high-resolution version of the clip's first frame (same pose and framing); leave it empty otherwise.
- **scale** (`Int`, default 2): Upscale factor: 2, 3 or 4 (480p to 2K is 3).
- **size** (`String`, default ""): Centre-crop the result to WIDTHxHEIGHT (2560x1440); empty keeps the input size x scale.
- **steps** (`Int`, default 2): Euler steps (the release: 2, also 1).
- **sigma** (`Float`, default 0.5): Noise the upscaled latent starts from (the release: 0.5).
- **seed** (`Seed`, default {"mode": "fixed", "value": 42})
- **picture_size** (`String`, default match clip, advanced): The size reference pictures are encoded at: match clip shrinks them to the output's pixel area (never enlarges); release uses the Ref2VA release's 2048 short edge (more detail, much more memory in the text encoder).

## Outputs

- **video** (`Video`)

Node type `graft.restore@1.0/TaoMateRefVSRUpscaleVideo`, category `restore/taomate`.
