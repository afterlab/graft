# Text encode with images (Qwen-Image 2.1)

Encode an instruction with one or more condition images for Qwen-Image 2.1 (edit, combine, restyle). Each picture is resized to about resolution x resolution pixels at its own aspect ratio (sides multiples of 32); that one picture goes to the Qwen3-VL-8B text encoder (alpha composited over white) and through the VAE (with alpha) into the latent tokens the transformer sees. Every picture of a batch is its own condition image, in input order. latent is an empty target sized like the last picture; encode a negative prompt with the same pictures when CFG is above 1.

## Inputs

- **Text encoder** (`Clip<A>`)
- **VAE** (`Vae<A>`)
- **text** (`String`, default "")
- **image1** (`Image`)
- **image2** (`Image`, optional)
- **image3** (`Image`, optional)
- **image4** (`Image`, optional)
- **image5** (`Image`, optional)
- **image6** (`Image`, optional)
- **alpha1** (`Mask`, optional): Alpha of image1: 1 = opaque (none: opaque).
- **alpha2** (`Mask`, optional): Alpha of image2: 1 = opaque (none: opaque).
- **alpha3** (`Mask`, optional): Alpha of image3: 1 = opaque (none: opaque).
- **alpha4** (`Mask`, optional): Alpha of image4: 1 = opaque (none: opaque).
- **alpha5** (`Mask`, optional): Alpha of image5: 1 = opaque (none: opaque).
- **alpha6** (`Mask`, optional): Alpha of image6: 1 = opaque (none: opaque).
- **resolution** (`Int`, default 1024): Side of the square area each picture and the target latent are sized to (the release uses 1024).

## Outputs

- **conditioning** (`Conditioning<A>`)
- **latent** (`Latent<A>`)

Node type `graft.core@1.0/TextEncodeQwenImage21Edit`, category `conditioning/text-encode`.
