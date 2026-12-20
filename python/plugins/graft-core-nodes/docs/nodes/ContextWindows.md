# Context windows

Sample a clip longer than the model's length in overlapping windows whose predictions are blended every step. Window and overlap are in pixel frames, rounded to the family's frames rule. Looped windows wrap around so the clip loops. Changes the model's descriptor only.

## Inputs

- **model** (`Model<A>`)
- **window_frames** (`Int`, default 81): Pixel frames per window.
- **overlap_frames** (`Int`, default 16): Pixel frames shared by neighbouring windows.
- **schedule** (`String`, default uniform)
- **fuse** (`String`, default pyramid): Blend weights across a window.
- **causal_anchor** (`Bool`, default false, advanced): Give each later window the frame before it as a throwaway first frame (causal models).

## Outputs

- **model** (`Model<A>`)

Node type `graft.core@1.0/ContextWindows`, category `sampling/advanced`.
