# Split detections

One mask per detected instance, as a list: ordered left to right, by area (largest first) or by score, keeping at most `limit` (0 keeps all). The list feeds per-item processing and counting.

## Inputs

- **detections** (`Opaque<graft.detect.detections>`)
- **order** (`String`, default left_right)
- **limit** (`Int`, default 0)

## Outputs

- **masks** (`List<Mask>`)

Node type `graft.detect@1.1/SplitDetections`, category `mask`.
