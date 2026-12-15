# Qwen-Image-Layered input

Prepare a picture for Qwen-Image-Layered: it is resized to the release's bucket (about 640x640 or 1024x1024 in its aspect), encoded with the Layered RGBA VAE and attached to both prompts as the picture to split; the latent holds the recomposed picture and the layers to sample (one batch row each). Caption the picture in the positive prompt (the release captions it itself when the prompt is empty; here write the caption, or generate one with a describe node).

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **VAE** (`Vae<A>`): The Qwen-Image-Layered RGBA VAE.
- **image** (`Image`)
- **alpha** (`Mask`, optional): 1 = opaque (resized to the image); without one the picture is opaque.
- **layers** (`Int`, default 4): RGBA layers to split the picture into.
- **resolution** (`String`, default 640): The release's bucket (640 is recommended for this version).

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **latent** (`Latent<A>`)

Node type `graft.core@1.0/QwenImageLayeredInput`, category `conditioning/image`.
