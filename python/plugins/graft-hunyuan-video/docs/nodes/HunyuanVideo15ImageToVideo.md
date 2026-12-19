# Image to video (HunyuanVideo 1.5)

Condition a HunyuanVideo 1.5 I2V model on a start image: the image is scaled to cover width x height and centre cropped, encoded with the VAE into the first latent frame of the condition the transformer reads, and through the SigLIP image encoder into 729 tokens next to the prompt's. Both conditionings get it; the latent is empty (length 4n+1, 24 fps). Use an I2V model file.

## Inputs

- **positive** (`Conditioning<hunyuan_video15>`)
- **negative** (`Conditioning<hunyuan_video15>`)
- **VAE** (`Vae<hunyuan_video15>`)
- **image_encoder** (`ModelFile<clip_vision>`): The SigLIP so400m-patch14-384 vision tower of the release.
- **start_image** (`Image`)
- **width** (`Int`, default 848)
- **height** (`Int`, default 480)
- **length** (`Int`, default 49): Frames (4n+1).
- **batch** (`Int`, default 1)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **positive** (`Conditioning<hunyuan_video15>`)
- **negative** (`Conditioning<hunyuan_video15>`)
- **latent** (`Latent<hunyuan_video15>`)

Node type `graft.hunyuan_video@1.0/HunyuanVideo15ImageToVideo`, category `conditioning/video`.
