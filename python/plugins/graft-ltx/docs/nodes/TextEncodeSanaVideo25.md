# Text encode (SANA-Video 2.5)

Encode a prompt for SANA-Video 2.5 with SANA's Qwen3-VL-4B (the release's template; six layers, 15360 features a token). The model reads three sections (integrated_multimodal_description, overall_soundscape, non_diegetic_music: SANA-Video prompt writes them); plain text becomes the description. At most 1024 tokens. The base model's negative is the empty prompt; the few-step model reads none.

## Inputs

- **Text encoder** (`Clip<A>`)
- **text** (`String`, default "")

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.ltx@1.0/TextEncodeSanaVideo25`, category `conditioning/text-encode`.
