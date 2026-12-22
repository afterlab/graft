# Text encode (MOSS-SoundEffect)

Encode a sound description (English or Chinese) for MOSS-SoundEffect: Qwen3-1.7B's last hidden state, at most 512 tokens, the padding rows zeroed. seconds above 0 appends `duration: X.Xs` as the model was trained (wire it from Empty MOSS-SoundEffect latent); 0 leaves the text as written (the negative prompt). An empty text is the unconditional prompt.

## Inputs

- **Text encoder** (`Clip<A>`)
- **text** (`String`, default "")
- **seconds** (`Float`, default 0.0): The clip's length, written into the prompt; 0: none (negative prompts).

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.music@1.0/TextEncodeMossSfx`, category `conditioning/text-encode`.
