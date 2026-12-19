# Text encode (LTX-2.5)

Encode a prompt for LTX-2.5 with its Gemma text encoder: the prompt after the BOS token, left-padded to 1024 tokens, all 49 hidden states normalised per token and projected once for the video and once for the audio stream (the projection in the text-encoder file). Describe the picture and the sound together; frame_rate is the clip's (the model times its positions in seconds). A negative prompt (dev) is a second encode.

## Inputs

- **Text encoder** (`Clip<ltx2>`)
- **text** (`String`, default "")
- **frame_rate** (`Float`, default 24.0): Frames per second of the clip (24, 25, 30 or 60 as trained); the audio length follows frames / fps.

## Outputs

- **conditioning** (`Conditioning<ltx2>`)

Node type `graft.ltx@1.0/TextEncodeLTX`, category `conditioning/text-encode`.
