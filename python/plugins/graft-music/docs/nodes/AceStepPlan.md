# ACE-Step plan and audio codes

The 5 Hz language model plans the song (BPM, key, time signature, duration, language and a rewritten caption, for what is not set) and writes its 5 Hz audio codes (5 per second). Feed the codes and the plan into ACE-Step generate.

## Inputs

- **LM** (`Model<ace_step_lm>`)
- **caption** (`String`, default "")
- **lyrics** (`String`, default "")
- **bpm** (`Int`, default 0): Beats per minute, 30 to 300; 0 leaves it to the model.
- **keyscale** (`String`, default ""): Key and scale, e.g. "A minor" or "F# major"; empty leaves it to the model.
- **time_signature** (`String`, default auto): Beats per bar (2, 3, 4 or 6).
- **language** (`String`, default en): Language of the lyrics (unknown for instrumentals).
- **duration** (`Float`, default 0.0): Seconds (10 to 600); 0 leaves it to the model.
- **write_codes** (`Bool`, default true): Off: only the plan (no audio codes).
- **rewrite_caption** (`Bool`, default true): Use the model's caption instead of yours.
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **temperature** (`Float`, default 0.85, advanced)
- **cfg** (`Float`, default 2.0, advanced): Guidance of the codes phase (1 = off).
- **top_k** (`Int`, default 0, advanced): 0 = off.
- **top_p** (`Float`, default 0.9, advanced): 1 = off.
- **negative_prompt** (`String`, default NO USER INPUT, advanced): The codes phase's unconditional prompt.

## Outputs

- **caption** (`String`)
- **lyrics** (`String`)
- **bpm** (`Int`)
- **keyscale** (`String`)
- **time_signature** (`String`)
- **language** (`String`)
- **duration** (`Float`)
- **codes** (`String`)
- **plan** (`String`)

Node type `graft.music@1.1/AceStepPlan`, category `music/ace-step`.
