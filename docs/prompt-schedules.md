# Prompt schedules, variation seeds and LoRA schedules

## Prompt scheduling and alternation

The text encode nodes (SD 1.5, SDXL, FLUX.1, FLUX.2, FLUX 3, Z-Image, Qwen-Image, Qwen-Image 2.1, Krea 2, Anima, MOSS, MiniMax H3-Image,
Wan and HunyuanVideo 1.5) take the A1111 schedule syntax. MiniMax H3 and LTX-2.5 make picture and sound together and cannot change the prompt
on the way: their nodes read a schedule as words and say so in the log. The prompt changes during sampling:

| Syntax | Meaning |
|---|---|
| `[from:to:when]` | `from` up to step `when`, `to` after it |
| `[to:when]` | `to` is added after step `when` |
| `[from::when]` | `from` is removed after step `when` |
| `[a\|b\|c]` | alternates every step: a, b, c, a, ... |

- `when` is a step number (`10`) or a fraction of the steps when written with a point (`0.5`, `.25`). `[cat:dog:10]` at
  20 steps uses cat for steps 1 to 10 and dog for 11 to 20, as does `[cat:dog:0.5]`.
- Schedules nest (`[cat:[dog|fox]:0.5]`) and may hold weights (`[(red:1.2):blue:8]`). A bracket without `|` or a trailing
  `:number` is the usual weight-down `[word]`; `\[` is a literal bracket. A time code (`[00:05]`, `[00:00-00:02]`) and a
  JSON list of objects are plain text too.
- Each different prompt is encoded once, when the encode node runs; the sampler switches between them per step, for the
  positive and the negative prompt alike. The node's output tokens are those of the first step.
- Steps are those of the sampler run: a Sampler (advanced) that starts at a later step counts from there.
- Limits: at most 64 different prompts per node. Nodes that change the tokens afterwards (Concat conditioning) turn the
  schedule off for that entry, keep the first step's prompt and say so in the log.

## Variation seed

Variation seed (sampling/advanced) sits between the model and the sampler. It blends the sampler's starting noise towards
the noise of a second seed: strength 0 gives exactly the sampler's seed, 1 gives the variation seed, small values (0.05 to 0.3)
give close variations of a picture. Ancestral and SDE samplers still add the sampler seed's noise during the steps.

## LoRA strength schedule

LoRA strength schedule (loaders/lora) goes after the LoRA loaders. Its keyframes are `when: multiplier` pairs, with `when` written
as in prompt schedules. Each keyframe applies after its step, and the multiplier is 1 before the first one:

- `0: 1, 0.5: 0` uses the LoRAs for the first half of the steps only;
- `0: 0, 0.3: 1` leaves them out of the first 30%;
- `lora` picks one LoRA by file name; empty schedules every LoRA on the model.

Each change of multiplier re-applies the LoRAs once, so a few keyframes cost little. Text-encoder LoRAs are not scheduled,
because the text is encoded before sampling starts.
