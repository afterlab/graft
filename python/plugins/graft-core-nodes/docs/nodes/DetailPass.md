# Detail pass

Redraw each region of a mask list at a higher resolution and paste it back: filter and order the masks, cut a padded crop around each, re-render it with the given model, conditioning and denoise (image to image, no masked denoise), then blend it back with a feathered mask. Takes the masks of Split detections, SAM and SAM 3.

## Inputs

- **Image** (`Image`)
- **Masks** (`List<Mask>`)
- **Labels (optional)** (`List<String>`, optional)
- **Scores (optional)** (`List<Float>`, optional)
- **Model** (`Model<A>`)
- **Positive** (`Conditioning<A>`)
- **Negative** (`Conditioning<A>`, optional)
- **VAE** (`Vae<A>`)
- **Seed** (`Seed`, optional, default {"mode": "random", "value": 0})
- **Steps** (`Int`, optional, default 20)
- **CFG** (`Float`, optional, default 6)
- **Sampler** (`String`, optional, default dpmpp_2m)
- **Scheduler** (`String`, optional, default karras)
- **Denoise** (`Float`, optional, default 0.4)
- **Crop padding** (`Int`, optional, default 32)
- **Crop size** (`Int`, optional, default 1024)
- **Feather** (`Int`, optional, default 16)
- **Grow mask** (`Int`, optional, default 8)
- **Min area** (`Float`, optional, default 0)
- **Max area** (`Float`, optional, default 1)
- **Order** (`String`, optional, default left_right)
- **Max regions** (`Int`, optional, default 0)

## Outputs

- **Image** (`Image`)
- **Regions redrawn** (`Int`)

Node type `graft.core@1.0/DetailPass`, category `detail`.
