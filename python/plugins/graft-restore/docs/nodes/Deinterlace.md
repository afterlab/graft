# Deinterlace

Remove interlacing combs from frames (ffmpeg yadif or bwdif). `double_rate` outputs one frame per field (twice the frames and twice the fps, smoother motion); otherwise one frame per input frame. `parity` is the field order; auto reads it from the frame, which on decoded images means top field first.

## Inputs

- **frames** (`Image`)
- **FPS** (`Float`, default 25.0): The frame rate of the footage; passed through (doubled with double_rate).
- **method** (`String`, default bwdif): bwdif is sharper, yadif a little faster.
- **double_rate** (`Bool`, default false): One output frame per field.
- **parity** (`String`, default auto)
- **only_interlaced** (`Bool`, default false, advanced): Leave frames that are not flagged interlaced alone (decoded images carry no flag, so this usually changes nothing).

## Outputs

- **frames** (`Image`)
- **FPS** (`Float`)

Node type `graft.restore@1.0/Deinterlace`, category `restore/prepass`.
