# Restore faces

Find the faces in an image and restore each one with GFPGAN v1.4 or RestoreFormer++ (a single forward pass, no sampling), then paste it back with a feathered edge. Faces are found with the YuNet detector, aligned to the FFHQ 512 template and put back through the inverse of the same transform. Fidelity keeps that much of the original face (0 = the network's result, 1 = the original). Upscale resizes the whole image and pastes the faces at the new size. Paste blend is the strength of the pasted face (1 = full). Images without a face pass through (resized when upscale is not 1).

## Inputs

- **image** (`Image`)
- **model** (`ModelFile<face_restore>`): A GFPGAN v1.4 or RestoreFormer++ file.
- **Face detector** (`ModelFile<annotator>`): The YuNet face detector (ONNX, from the OpenCV Zoo).
- **fidelity** (`Float`, default 0.0): How much of the original face to keep.
- **upscale** (`Float`, default 1.0): Resize the whole image by this factor.
- **Only center face** (`Bool`, default false): Restore only the face nearest the middle of the image.
- **Paste blend** (`Float`, default 1.0): Strength of the pasted faces.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **image** (`Image`)

Node type `graft.restore@1.0/RestoreFaces`, category `restore/faces`.
