# Join audio-video latent

One joint latent from a video latent and an audio latent of the same model family (their noise masks become the parts' masks). A part whose mask is all 0 is kept as it is while the other is generated.

## Inputs

- **video** (`Latent<A>`)
- **audio** (`Latent<B>`)

## Outputs

- **latent** (`Latent<A>`)

Node type `graft.core@1.1/JoinAVLatent`, category `latent/av`.
