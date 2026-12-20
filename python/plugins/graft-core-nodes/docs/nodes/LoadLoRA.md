# Load LoRA

Patch a model (and its text encoders) with a LoRA: kohya (also dynamic rank), LyCORIS LoCon (with Tucker), LoHa, LoKr, OFT, BOFT, GLoRA, full diff, bias-only distillation files and DoRA, on every family with LoRA support (kohya, musubi-tuner, XLabs, diffusers / ai-toolkit, PEFT and DiffSynth layouts). Separate model and text encoder strengths; chain several to stack them. Base weights stay loaded: fp16 / bf16 weights are merged (the originals kept by reference), streamed models are patched block by block as they arrive, fp8 / GGUF / NF4 / int8 weights get a side path or, with bake, are requantised with the LoRA in. Every key must map: anything that does not fails with a report.

## Inputs

- **model** (`Model<A>`)
- **Text encoder** (`Clip<A>`, optional): Leave empty to patch the model only.
- **LoRA** (`ModelFile<lora>`)
- **Strength model** (`Float`, default 1.0)
- **Strength text encoder** (`Float`, default 1.0)
- **apply** (`String`, default auto, advanced): auto merges into fp16 / bf16 weights and uses a side path on quantised ones; side_path never touches the base weights; bake also requantises fp8 and int8 weights with the LoRA in (seeded stochastic rounding, base speed; for a LoRA set that stays the same).
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<A>`)
- **Text encoder** (`Clip<A>`)

Node type `graft.core@1.1/LoadLoRA`, category `loaders/lora`.
