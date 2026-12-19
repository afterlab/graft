# Apply PuLID (SDXL, FLUX.1)

Keep a person's face in an SDXL or FLUX.1 render with PuLID: the reference face (ArcFace and EVA02-CLIP features) becomes id tokens the network attends to. The PuLID file decides the family. SDXL: fidelity keeps the face closer, style leaves the prompt more room; the release suggests weight 0.8 there, 1.0 on FLUX.

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`, optional): Receives the uncond id tokens (SDXL CFG); leave unwired for FLUX without CFG.
- **PuLID** (`ModelFile<identity_adapter>`): PuLID weights: v1.1 for SDXL or v0.9 for FLUX.1 (safetensors).
- **EVA02-CLIP** (`ModelFile<clip_vision>`): EVA02-CLIP-L/14 at 336 px, the face encoder PuLID was trained with: the 336 px s6B release, not the 224-to-336 one (weights-only pickle or safetensors).
- **image** (`Image`): The reference face; several images are read together.
- **Face detector** (`ModelFile<annotator>`): Face detector with five keypoints: SCRFD (ONNX) from the antelopev2 set.
- **Face recognizer** (`ModelFile<annotator>`): ArcFace face recognizer (ONNX, 112 x 112 input, 512-wide embedding) from the antelopev2 set.
- **Face parser** (`ModelFile<annotator>`, optional): BiSeNet face parsing (the release's mask of the face). Unwired, an ellipse over the aligned face is used.
- **weight** (`Float`, default 1.0): How strongly the face guides: a factor on its attention (1 = as trained, below 0 pushes away).
- **method** (`String`, default fidelity): SDXL only: fidelity or style (FLUX ignores it).
- **start_percent** (`Float`, default 0.0)
- **end_percent** (`Float`, default 1.0)
- **attn_mask** (`Mask`, optional, advanced): Where the identity applies (frame space).
- **device** (`String`, default auto, advanced): Where the face models run: auto uses onnxruntime's CUDA provider when it is installed, else the CPU.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **face** (`Image`)

Node type `graft.control@1.0/ApplyPuLID`, category `conditioning/identity`.
