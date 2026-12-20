# Video to video latent

Prepare a clip for video to video and encode it with a video VAE: set its frame rate, take a range of frames, fit it to a size (centre crop or stretch), cut it to the family's frames rule, then encode. Feed the latent to the Sampler at a denoise below 1 (about 0.5 to 0.7): the clip's motion and layout stay, the prompt changes the look. A joint audio-video family (LTX) gets a zero audio part to generate; set the video part's denoise with Audio-video part sampling and leave the Sampler's at 1. Outputs the prepared clip too.

## Inputs

- **VAE** (`Vae<A>`)
- **video** (`Video`)
- **width** (`Int`, default 0): 0 = the clip's width.
- **height** (`Int`, default 0): 0 = the clip's height.
- **fit** (`String`, default crop): How a clip of another shape fills the size.
- **FPS** (`Float`, default 0.0): 0 = the clip's rate; else frames are dropped or repeated to this rate (the duration stays).
- **start_frame** (`Int`, default 0): First frame taken (after the frame rate change).
- **max_frames** (`Int`, default 0): 0 = to the end; cut down to the frames rule either way.
- **tiled** (`Bool`, default false): Encode in overlapping spatial tiles.
- **tile_size** (`Int`, default 512, advanced): Tile side in pixels.
- **temporal_chunk** (`Int`, default 0, advanced): Latent frames per time chunk after the first (VAEs that chunk in time); 0 = the VAE's own choice.

## Outputs

- **latent** (`Latent<A>`)
- **video** (`Video`)
- **frames** (`Int`)

Node type `graft.core@1.0/VideoToVideoLatent`, category `latent/vae`.
