# OpenPose (DWPose)

Whole-body pose map for ControlNets: DWPose keypoints drawn in the OpenPose colours (body, hands, face). Also returns the keypoints as OpenPose JSON. Runs on onnxruntime: the CPU unless its CUDA provider is installed.

## Inputs

- **image** (`Image`)
- **detector** (`ModelFile<annotator>`): Person detector (ONNX, YOLOX style).
- **pose** (`ModelFile<annotator>`): Whole-body pose model (ONNX, DWPose).
- **body** (`Bool`, default true): Draw the body skeleton.
- **hands** (`Bool`, default true): Draw the hands.
- **face** (`Bool`, default true): Draw the face points.
- **resolution** (`Int`, default 1024): Short side the annotator runs at; 0 = input size. The map is resized back to the input size.
- **device** (`String`, default auto, advanced): auto uses onnxruntime's CUDA provider when it is installed, else the CPU.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **map** (`Image`)
- **keypoints** (`String`)

Node type `graft.control@1.0/OpenPose`, category `control/preprocessors`.
