# Text encode (Qwen-Image-Edit)

Encode an edit instruction for Qwen-Image-Edit 2509 / 2511 with up to three pictures: the text encoder reads each picture (at about 384x384) as "Picture 1", "Picture 2" ... before the instruction, and with a VAE connected each picture is also encoded (at about 1024x1024) as a reference the model edits from. Encode the negative prompt with this node and the same pictures too (an empty negative is the release's single space). Set the output size with Empty latent (about 1024x1024 in the last picture's aspect is the release's default).

## Inputs

- **Text encoder** (`Clip<A>`)
- **text** (`String`, default "")
- **Picture 1** (`Image`, optional)
- **Picture 2** (`Image`, optional)
- **Picture 3** (`Image`, optional)
- **VAE** (`Vae<A>`, optional): The Qwen-Image VAE: the pictures also become reference latents (leave unset to add them with Reference latent).

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.0/TextEncodeQwenImageEdit`, category `conditioning/text-encode`.
