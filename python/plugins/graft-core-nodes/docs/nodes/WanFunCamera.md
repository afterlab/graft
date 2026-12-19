# Wan Fun camera

A camera trajectory for Wan Fun Control-Camera: one preset move, or two at once (their rotations and translations add), reached at the end of the clip at speed 1. Wire it to camera on Wan Fun control. The trajectory text can also be written by hand: JSON rows of fx fy cx cy 0 0 and a 3 x 4 world-to-camera matrix.

## Inputs

- **move** (`String`, default zoom in)
- **move_2** (`String`, default static): A second move made at the same time (static: none).
- **speed** (`Float`, default 1.0)
- **frames** (`Int`, default 81): Pixel frames (the clip's length).
- **fx** (`Float`, default 0.474812461, advanced): Focal length / width (1280 x 720 frame).
- **fy** (`Float`, default 0.844111024, advanced): Focal length / height.
- **cx** (`Float`, default 0.5, advanced)
- **cy** (`Float`, default 0.5, advanced)

## Outputs

- **camera trajectory** (`String`)

Node type `graft.core@1.0/WanFunCamera`, category `conditioning/video`.
