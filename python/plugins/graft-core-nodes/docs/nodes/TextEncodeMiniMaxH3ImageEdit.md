# Text encode with pictures (MiniMax H3-Image edit)

Encode an edit for MiniMax H3-Image: up to four pictures and a prompt that refers to them as Picture 1, Picture 2 ... Picture 4. Every picture is read twice: by the Qwen3-VL encoder (a vision block after its label 'Picture i:', short edge 1024) and by the VAE as a reference latent that keeps the picture's own size (short edge 1024-2048, sides a multiple of 32). The output size is the canvas's, not the pictures'.

## Inputs

- **Text encoder** (`Clip<h3_image>`)
- **VAE** (`Vae<h3_image>`)
- **text** (`String`, default "")
- **image_1** (`Image`)
- **image_2** (`Image`, optional)
- **image_3** (`Image`, optional)
- **image_4** (`Image`, optional)

## Outputs

- **conditioning** (`Conditioning<h3_image>`)

Node type `graft.core@1.2/TextEncodeMiniMaxH3ImageEdit`, category `conditioning/text-encode`.
