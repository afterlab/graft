# Step cache

Faster sampling by reusing the network's recent work on steps where its input barely changed. fbcache (First Block Cache) runs the first transformer block every step and skips the rest when that block's change is under the threshold; teacache skips the whole network call while the estimated change of the network's output (its input change times the rate measured between computed calls) stays under it and also works for the SD 1.5 and SDXL UNets; auto picks fbcache for transformer models and teacache otherwise. Higher thresholds skip more and change the picture more (fbcache about 0.08 to 0.15, teacache on a UNet about 0.1 to 0.2); 0 never skips and gives the same picture as without this node. The first step, the last step and steps outside start to end percent (progress 0 to 1) always run: the defaults keep the first 20 % (where the composition forms) and the last 10 % (fine detail) uncached; max consecutive skips (0: no limit) forces a full step after that many skips. The log says how many network calls were skipped.

## Inputs

- **model** (`Model<A>`)
- **method** (`String`, default auto)
- **threshold** (`Float`, default 0.1): A step is skipped while the change stays under this; 0 never skips.
- **start_percent** (`Float`, default 0.2): No call is skipped before this much progress: the composition forms in the first steps.
- **end_percent** (`Float`, default 0.9): No call is skipped after this much progress: the last steps refine detail.
- **max_consecutive_skips** (`Int`, default 3, advanced)

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/StepCache`, category `sampling/advanced`.
