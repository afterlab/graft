# Face detailer

Find every face, redraw each one at a higher resolution with an inpainting pass and paste it back. Ships with the detect plugin as the FaceDetailer node.

## Inputs

- **Image** (`Image`)
- **Model** (`Model<A>`)
- **Positive** (`Conditioning<A>`)
- **Negative** (`Conditioning<A>`, optional)
- **VAE** (`Vae<A>`)
- **Detector** (`ModelFile<detector>`)
- **SAM (optional)** (`ModelFile<sam>`, optional)
- **Seed** (`Seed`, optional, default {"mode": "random", "value": 0})
- **Steps** (`Int`, optional, default 20)
- **CFG** (`Float`, optional, default 6.0)
- **Sampler** (`String`, optional, default dpmpp_2m)
- **Scheduler** (`String`, optional, default karras)
- **Denoise** (`Float`, optional, default 0.4)
- **Crop padding** (`Int`, optional, default 32)
- **Crop size** (`Int`, optional, default 1024)
- **Feather** (`Int`, optional, default 16)
- **Grow mask** (`Int`, optional, default 8)
- **Min confidence** (`Float`, optional, default 0.5)

## Outputs

- **Image** (`Image`)
- **Face mask** (`Mask`)

Node type `graft.detect@1.1/FaceDetailer`, category `detail`.
