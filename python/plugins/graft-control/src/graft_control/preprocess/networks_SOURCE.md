# Annotator network definitions

Both definitions in `networks.py` are written for this plugin to match the layouts of the published weights (tensor
names and shapes); they load plain state dicts only. No weights are bundled; users supply annotator files.

| Network | Architecture origin | Licence of the architecture code |
|---|---|---|
| `HedNet` | the HED edge detector of the ControlNet annotator set (`ControlNetHED`), after Xie and Tu, "Holistically-Nested Edge Detection" | Apache-2.0 |
| `da3.DepthAnything3` (own file `da3.py`) | Depth Anything 3 (ByteDance Seed), a DINOv2 backbone with alternating local/global blocks, 2D rotary positions and a DPT or dual-DPT head; the published weights use that layout, only the single-image path is built | Apache-2.0 (the DA3-SMALL, DA3-BASE and DA3MONO/METRIC-LARGE weights; check the licence of each checkpoint, the giant and nested variants are not Apache) |
| `edge_nets.PiDiNet` | Pixel Difference Networks for Efficient Edge Detection (Su et al., ICCV 2021), the `carv4` layout with CDCM and CSAM heads as used by the ControlNet soft-edge annotator; the pixel-difference kernels are derived from the stored plain 3x3 weights | MIT (reference) / Apache-2.0 (ControlNet annotator port) |
| `edge_nets.MobileV2MLSDLarge` | M-LSD (Gu et al., 2021), large model on a MobileNetV2 trunk, after the lllyasviel/ControlNet annotator | Apache-2.0 |
| `anime.UnetGenerator` | Anime2Sketch (Xiaoyu Xiang), the eight-level pix2pix U-Net with instance norm, the line-art generator of the anime line-art annotator | MIT |
| `seg.py` (no own network) | transformers `UperNetForSemanticSegmentation` with a ConvNeXt backbone (openmmlab upernet-convnext-small, ADE20K) | Apache-2.0; ADE20K colours in `seg_palette.py` are the dataset's class colours |
| `LineartGenerator` | "Learning to generate line drawings that convey geometry and semantics" (informative drawings), the `Generator` with instance norm | MIT |

The annotator weights themselves are distributed by their authors under their own terms (see contract
control-media.md section 5, question 2); this plugin only reads files the user places in the model folders.
