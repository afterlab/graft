# Image to SVG (Unlimited-SVG)

Redraw a picture as an editable SVG with Unlimited-SVG. The picture is padded to a 2048 x 2048 square on grey (transparent parts, from the mask, become white) and the model writes the SVG, shown on the node as it grows; the first <svg>…</svg> comes out as text and as a file. Temperature 0 (the default) always writes the same SVG; the authors advise 0 to 0.3 for diagrams, charts and drawings that need exact detail, 0.5 to 0.8 for photos (it avoids repeating loops). An answer without a complete SVG (max_new_tokens reached) is an error; its text is saved in the outputs folder.

## Inputs

- **Unlimited-SVG** (`Opaque<graft.core.unlimited_svg>`)
- **image** (`Image`)
- **mask** (`Mask`, optional): Alpha of the picture (1 = opaque): what is transparent becomes white, as the release does.
- **temperature** (`Float`, default 0.0): 0: the most likely token every time (greedy, the release's default). Higher: sampled, from the 50 most likely.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}): Used when temperature is above 0.
- **max_new_tokens** (`Int`, default 30000, advanced): The longest answer, in tokens (the release allows 30,000).

## Outputs

- **SVG text** (`String`)
- **SVG** (`File<image/svg+xml>`)

Node type `graft.core@1.0/UnlimitedSVGImageToSVG`, category `image/unlimited-svg`.
