# Wan InfiniteTalk decode

Decode an InfiniteTalk / MultiTalk clip: a clip that continues the video drops its motion frames, the rest is appended to the video so far. With the speech wired the video is cut to the speech's length (the last clip runs past it) and the speech is muxed in.

## Inputs

- **VAE** (`Vae<A>`)
- **latent** (`Latent<A>`)
- **positive** (`Conditioning<A>`): The positive output of the clip's Wan InfiniteTalk to video node.
- **previous_video** (`Video`, optional)
- **audio** (`Audio`, optional): The audio output of Wan InfiniteTalk to video.

## Outputs

- **video** (`Video`)

Node type `graft.core@1.0/WanInfiniteTalkDecode`, category `latent/vae`.
