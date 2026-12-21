# Kandinsky ImageSR upscale

Clean up (x1) or upscale (x2, x4) pictures in one step with Kandinsky ImageSR 2.0 or 2.0 Flash and the FLUX.1 VAE. creativity 0-8 picks how much new detail the model may invent (4 = the release's default). 2.0 works in overlapping 1024 px tiles; Flash corrects the whole picture at once and keeps the input's colours.

## Inputs

- **model** (`Model<kandinsky_imagesr>`)
- **VAE** (`Vae<flux1>`)
- **image** (`Image`)
- **scale** (`String`, default x4): x1 cleans the picture at its size.
- **creativity** (`Int`, default 4): 0 keeps closest to the input, 8 adds the most detail (the flow time t of the release's tables).
- **tile** (`Int`, default 1024, advanced): Flash: the VAE's patch side in output px. 2.0 always works in 1024 px tiles (its tables were made for them) and takes only 1024 here.
- **overlap** (`Float`, default 0.25, advanced): Share of a tile (2.0) or VAE patch (Flash) that overlaps the next one, blended with a Hann window.

## Outputs

- **image** (`Image`)

Node type `graft.restore@1.0/KandinskyImageSRUpscale`, category `restore/kandinsky-imagesr`.
