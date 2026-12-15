# LoRA strength schedule

Change LoRA strengths during sampling. Keyframes are when: multiplier pairs; when is a step number, or a fraction of the steps when written with a point (0.5); a keyframe applies after that step, and before the first one the multiplier is 1. "0: 1, 0.5: 0" uses the LoRAs for the first half only, "0: 0, 0.3: 1" leaves them out of the first 30%. lora names one LoRA file (empty: every LoRA on the model). Each change of multiplier re-applies the LoRAs once, so a few keyframes cost little.

## Inputs

- **model** (`Model<A>`)
- **keyframes** (`String`, default 0: 1, 0.5: 0)
- **lora** (`String`, default "", advanced): LoRA file name (without folder); empty schedules every LoRA.

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/LoraStrengthSchedule`, category `loaders/lora`.
