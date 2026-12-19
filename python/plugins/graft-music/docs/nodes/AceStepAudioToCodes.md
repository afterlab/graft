# ACE-Step audio to codes

The 5 Hz audio codes of a clip (VAE latents through the DiT's FSQ tokenizer), for covers driven by codes or editing them.

## Inputs

- **model** (`Model<A>`)
- **VAE** (`Vae<A>`)
- **audio** (`Audio`)

## Outputs

- **codes** (`String`)

Node type `graft.music@1.0/AceStepAudioToCodes`, category `music/ace_step`.
