# Text encode with images (Qwen-Image 2.1)

Encode an instruction with one or more condition images for Qwen-Image 2.1 (edit, combine, restyle). Each picture is resized to about resolution x resolution pixels at its own aspect ratio (sides multiples of 32); that one picture goes to the Qwen3-VL-8B text encoder (alpha composited over white) and through the VAE (with alpha) into the latent tokens the transformer sees. Every picture of a batch is its own condition image, in input order. latent is an empty target sized like the last picture; encode a negative prompt with the same pictures when CFG is above 1.

## Inputs

- **Text encoder** (`Clip<A>`)
- **VAE** (`Vae<A>`)
- **text** (`String`, default "")
- **image_1** (`Image`)
- **image_2** (`Image`, optional)
- **image_3** (`Image`, optional)
- **image_4** (`Image`, optional)
- **image_5** (`Image`, optional)
- **image_6** (`Image`, optional)
- **alpha_1** (`Mask`, optional): Alpha of image_1: 1 = opaque (none: opaque).
- **alpha_2** (`Mask`, optional): Alpha of image_2: 1 = opaque (none: opaque).
- **alpha_3** (`Mask`, optional): Alpha of image_3: 1 = opaque (none: opaque).
- **alpha_4** (`Mask`, optional): Alpha of image_4: 1 = opaque (none: opaque).
- **alpha_5** (`Mask`, optional): Alpha of image_5: 1 = opaque (none: opaque).
- **alpha_6** (`Mask`, optional): Alpha of image_6: 1 = opaque (none: opaque).
- **resolution** (`Int`, default 1024): Side of the square area each picture and the target latent are sized to (the release uses 1024).

## Outputs

- **conditioning** (`Conditioning<A>`)
- **latent** (`Latent<A>`)

Node type `graft.core@1.1/TextEncodeQwenImage21Edit`, category `conditioning/text-encode`.
