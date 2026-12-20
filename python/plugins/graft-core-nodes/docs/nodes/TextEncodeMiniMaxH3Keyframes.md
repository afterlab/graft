# Text encode with keyframes (MiniMax H3 FL2VA)

Encode a MiniMax H3 first/last-frame request (FL2VA): the keyframes come from Frame guide nodes with role keyframe at frame 0 (first) and/or -1 (last). Each keyframe is put on the latent's canvas (cover-cropped when its shape differs), read by the Qwen3-VL encoder (a vision block after its label '<Picture i>: ', before the prompt) and by the video VAE as one latent frame the whole run is anchored to. Refer to them as Picture 1 / Picture 2 in the prompt if you like; describe the motion and the sound.

## Inputs

- **Text encoder** (`Clip<h3>`)
- **Video VAE** (`Vae<h3>`)
- **latent** (`Latent<h3>`): The latent to sample (its size and frame count place the keyframes).
- **Frame guides** (`Opaque<graft.core.frame_guides>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<h3>`)

Node type `graft.core@1.0/TextEncodeMiniMaxH3Keyframes`, category `conditioning/text-encode`.
