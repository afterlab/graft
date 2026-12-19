# Deflicker

Even out frame-to-frame brightness flicker. Each frame's mean brightness is pulled to the average over the `window` frames around it (the frame itself in the middle; fewer at the ends, and a batch shorter than the window uses all of it) by multiplying the frame. Random flicker shrinks with the square root of the window; a window longer than the brightness changes the footage really has (a fade, a light going on) smooths those too.

## Inputs

- **frames** (`Image`)
- **window** (`Int`, default 15): Frames averaged (2-129).
- **mode** (`String`, default am): Averaging used for the target: am arithmetic, gm geometric, hm harmonic, qm quadratic, cm cubic, pm power mean (exponent 5, leans to the brighter frames), median.

## Outputs

- **frames** (`Image`)

Node type `graft.restore@1.0/Deflicker`, category `restore/prepass`.
