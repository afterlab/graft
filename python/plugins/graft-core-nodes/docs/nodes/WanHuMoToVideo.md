# Wan HuMo to video

Conditioning for HuMo: up to four reference pictures of the person (or props) and an audio track (speech or singing, encoded with Whisper-large-v3) on the positive prompt, and HuMo's guidance mix of text, picture and audio passes (the Sampler's cfg is the text scale; audio_scale and image_scale are the others). Without pictures the clip follows text and audio; without audio, text and pictures. The latent holds the clip and one latent frame per picture after it: sample it, then Wan HuMo trim references before VAE decode video. HuMo was trained on 97-frame clips at 25 fps (480p and 720p).

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **VAE** (`Vae<A>`)
- **audio** (`Audio`, optional)
- **audio encoder** (`ModelFile<audio_encoder>`, optional): Whisper-large-v3 (whisper_large_v3): needed with audio.
- **references** (`Image`, optional): Reference pictures (at most 4 in all; a batch counts as several), each fitted to the video size on white. A list, at least 1: the "Add" row under the last one adds another (a click, a wire dropped on it, or Alt+A with the node selected); the x on a row takes it out and the ones below move up.
- **width** (`Int`, default 832)
- **height** (`Int`, default 480)
- **frames** (`Int`, default 97): Pixel frames (4n+1) at 25 fps.
- **audio_scale** (`Float`, default 5.5): Audio guidance (HuMo 17B 5.5, HuMo 1.7B 7.5).
- **image_scale** (`Float`, default 4.0): Picture guidance, HuMo 1.7B only (4.0); HuMo 17B mixes the pictures through the text scale.
- **step_change** (`Float`, default 980.0, advanced): HuMo 17B: above this model time (of 1000) the negative pass keeps the pictures; below it the text scale is lowered by 2 (the release's rule).
- **batch** (`Int`, default 1, advanced)

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **latent** (`Latent<A>`)

Node type `graft.core@1.1/WanHuMoToVideo`, category `conditioning/video`.
