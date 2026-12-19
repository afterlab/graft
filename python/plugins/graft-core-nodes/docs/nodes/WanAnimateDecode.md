# Wan Animate decode

Decode a Wan Animate or Animate-2 segment: the reference latent frame is dropped, a continuing segment drops its overlap frames, and the result is appended to the video so far. max_frames (0 = all) cuts the video to the driving clip's length; optional audio is fitted to it.

## Inputs

- **VAE** (`Vae<A>`)
- **latent** (`Latent<A>`)
- **positive** (`Conditioning<A>`): The positive output of the segment's Wan Animate to video node.
- **previous_video** (`Video`, optional)
- **max_frames** (`Int`, default 0)
- **audio** (`Audio`, optional)

## Outputs

- **video** (`Video`)

Node type `graft.core@1.0/WanAnimateDecode`, category `latent/vae`.
