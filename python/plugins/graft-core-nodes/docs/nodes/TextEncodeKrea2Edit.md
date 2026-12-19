# Text encode (Krea 2 edit)

Encode an edit instruction for Krea 2 reference editing with Qwen3-VL-4B looking at the reference pictures (one or two: the scene, then the subject), as the Krea 2 edit LoRAs were trained. Use with Krea 2 edit reference (same pictures, same order) and an edit LoRA. With guidance above 0 (Raw) wire a second one with an empty instruction and the same pictures as the negative. The text encoder needs its vision tower (Load text encoder, vision auto).

## Inputs

- **Text encoder** (`Clip<A>`)
- **text** (`String`, default "")
- **image** (`Image`): The picture to edit (two-picture edits: the scene).
- **image_2** (`Image`, optional): A second reference (two-picture edits: the subject).
- **grounding_px** (`Int`, default 768, advanced): Longest side the encoder sees (0: as is). Lower follows the instruction more, higher keeps more likeness; the LoRAs were trained at 384 to 768.

## Outputs

- **conditioning** (`Conditioning<A>`)

Node type `graft.core@1.1/TextEncodeKrea2Edit`, category `conditioning/text-encode`.
