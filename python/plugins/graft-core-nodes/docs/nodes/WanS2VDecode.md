# Wan S2V decode

Decode a Wan S2V clip the way the release does: behind its motion frames (or, for the first clip, its reference latent, then the first 3 frames dropped), and append it to the previous video. Optional audio is fitted to the whole video.

## Inputs

- **VAE** (`Vae<A>`)
- **latent** (`Latent<A>`)
- **positive** (`Conditioning<A>`): The positive output of the clip's Wan sound to video node.
- **previous_video** (`Video`, optional)
- **audio** (`Audio`, optional)

## Outputs

- **video** (`Video`)

Node type `graft.core@1.0/WanS2VDecode`, category `latent/vae`.
