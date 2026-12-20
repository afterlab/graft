# Bake LoRAs into checkpoint

Add up to three LoRAs permanently to a checkpoint and save the result in `merges` inside the output folder, a model folder of Graft's own (or in the folder set on the node) (LoRA, LoCon, LoHa, LoKr, full diff and DoRA). The LoRA must use the checkpoint's own module names (kohya names of the LDM layout, or the file's native layout); adapters that do not apply stop the bake unless skip_unmapped is set. Other layouts go through Load LoRA. Baking runs in float32 and the result is stored as chosen. The new file keeps the checkpoint's prediction type (eps or v-pred).

## Inputs

- **Checkpoint** (`ModelFile<checkpoint>`)
- **LoRA 1** (`ModelFile<lora>`)
- **strength_1** (`Float`, default 1.0)
- **LoRA 2** (`ModelFile<lora>`, optional)
- **strength_2** (`Float`, default 1.0)
- **LoRA 3** (`ModelFile<lora>`, optional)
- **strength_3** (`Float`, default 1.0)
- **filename_prefix** (`String`, default baked): Name of the saved file (`_NNNNN` is added); may name a sub-folder.
- **folder** (`String`, default ""): Where to save. Empty: `merges` in the outputs folder (the project's, else the one in Preferences). A relative folder is inside the outputs folder, and a missing one is made.
- **store** (`String`, default keep): How floats are stored: keep = as in checkpoint A, fp16 / bf16 / fp32, or fp8 (large linear weights as scaled fp8 with seeded stochastic rounding, the rest in 16 bit).
- **skip_unmapped** (`Bool`, default false, advanced): Bake the adapters that map and skip the rest (reported).
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}, advanced): Seeds fp8 stochastic rounding.

## Outputs

- **file** (`File<application/octet-stream>`)
- **report** (`String`)

Node type `graft.utils@1.1/BakeLoRA`, category `models/merge`.
