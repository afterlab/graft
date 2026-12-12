# Annotator network definitions

Both definitions in `networks.py` are written for this plugin to match the layouts of the published weights (tensor
names and shapes); they load plain state dicts only. No weights are bundled; users supply annotator files.

| Network | Architecture origin | Licence of the architecture code |
|---|---|---|
| `HedNet` | the HED edge detector of the ControlNet annotator set (`ControlNetHED`), after Xie and Tu, "Holistically-Nested Edge Detection" | Apache-2.0 |
| `LineartGenerator` | "Learning to generate line drawings that convey geometry and semantics" (informative drawings), the `Generator` with instance norm | MIT |

The annotator weights themselves are distributed by their authors under their own terms (see contract
control-media.md section 5, question 2); this plugin only reads files the user places in the model folders.
