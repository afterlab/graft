# Apply InstantID (SDXL)

Keep a person's face in an SDXL render: the reference face's identity drives the UNet (IP-Adapter cross attention, ip_weight) and the IdentityNet ControlNet follows the face keypoints (cn_strength). Wire keypoint_image to place the face like another image; lower both weights for more prompt freedom.

## Inputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`, optional): Receives the uncond face tokens and the IdentityNet (the reference behaviour). Unwired, the negative runs without either.
- **InstantID adapter** (`ModelFile<identity_adapter>`): The InstantID adapter file (ip-adapter weights: resampler and attention layers; weights-only pickle or safetensors).
- **IdentityNet** (`ModelFile<controlnet>`): InstantID's ControlNet (SDXL).
- **image** (`Image`): The reference face; several images are averaged.
- **keypoint_image** (`Image`, optional): Take the face position and pose from this image instead of the reference.
- **Face detector** (`ModelFile<annotator>`): Face detector with five keypoints: SCRFD (ONNX) from the antelopev2 set.
- **Face recognizer** (`ModelFile<annotator>`): ArcFace face recognizer (ONNX, 112 x 112 input, 512-wide embedding) from the antelopev2 set.
- **ip_weight** (`Float`, default 0.8): Identity strength in the UNet's cross attention.
- **cn_strength** (`Float`, default 0.8): IdentityNet (keypoint ControlNet) strength.
- **start_percent** (`Float`, default 0.0)
- **end_percent** (`Float`, default 1.0)
- **attn_mask** (`Mask`, optional, advanced): Where the identity and the keypoint control apply (frame space).
- **device** (`String`, default auto, advanced): Where the face models run: auto uses onnxruntime's CUDA provider when it is installed, else the CPU.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **positive** (`Conditioning<A>`)
- **negative** (`Conditioning<A>`)
- **keypoint_image** (`Image`)

Node type `graft.control@1.1/ApplyInstantID`, category `conditioning/identity`.
