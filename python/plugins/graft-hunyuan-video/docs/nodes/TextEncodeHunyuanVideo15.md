# Text encode (HunyuanVideo 1.5)

Encode a prompt for HunyuanVideo 1.5: Qwen2.5-VL-7B with the release's system turn (layer 26 states), plus the byT5 glyph tokens of any quoted text when the glyph encoder is wired. Use a second encode (often empty) as the negative prompt; cfg-distilled models sample at CFG 1 without one.

## Inputs

- **Text encoder** (`Clip<hunyuan_video15>`)
- **text** (`String`, default "")
- **Glyph encoder** (`Clip<hunyuan_video15>`, optional)

## Outputs

- **conditioning** (`Conditioning<hunyuan_video15>`)

Node type `graft.hunyuan_video@1.0/TextEncodeHunyuanVideo15`, category `conditioning/text-encode`.
