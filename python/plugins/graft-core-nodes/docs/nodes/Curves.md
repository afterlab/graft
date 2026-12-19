# Curves

Tone curves. The curve is a list of [x, y] control points in 0..1 (the master curve), or an object with any of master, r, g and b; the master curve runs first, then each colour channel's own curve. Points are joined by a monotone cubic, so a curve never overshoots. `strength` mixes with the original.

## Inputs

- **image** (`Image`)
- **curve** (`String`, default {"master": [[0, 0], [1, 1]]}): Control points as JSON: [[x, y], ...] or {"master": [...], "r": [...], "g": [...], "b": [...]}.
- **strength** (`Float`, default 1.0): Share of the result, 0 to 1 (0 = the original).

## Outputs

- **image** (`Image`)

Node type `graft.core@1.0/Curves`, category `image/adjust`.
