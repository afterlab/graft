# Annotator network definitions

Both definitions in `networks.py` are written for this plugin to match the layouts of the published weights (tensor
names and shapes); they load plain state dicts only. No weights are bundled; users supply annotator files.

| Network | Architecture origin | Licence of the architecture code |
|---|---|---|
| `HedNet` | the HED edge detector of the ControlNet annotator set (`ControlNetHED`), after Xie and Tu, "Holistically-Nested Edge Detection" | Apache-2.0 |
| `da3.DepthAnything3` (own file `da3.py`) | Depth Anything 3 (ByteDance Seed), a DINOv2 backbone with alternating local/global blocks, 2D rotary positions and a DPT or dual-DPT head; the published weights use that layout, only the single-image path is built | Apache-2.0 (the DA3-SMALL, DA3-BASE and DA3MONO/METRIC-LARGE weights; check the licence of each checkpoint, the giant and nested variants are not Apache) |
| `LineartGenerator` | "Learning to generate line drawings that convey geometry and semantics" (informative drawings), the `Generator` with instance norm | MIT |

The annotator weights themselves are distributed by their authors under their own terms (see contract
control-media.md section 5, question 2); this plugin only reads files the user places in the model folders.
