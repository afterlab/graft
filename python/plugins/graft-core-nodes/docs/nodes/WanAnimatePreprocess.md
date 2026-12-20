# Wan Animate preprocess

The Wan 2.2 Animate inputs from a driving clip, as the release makes them: the clip at no more than fps, the person found with the YOLOv10m detector, whole-body keypoints with ViTPose-H (both ONNX graphs, run by onnxruntime), the pose video (the release's skeleton and hands on black) and the 512 x 512 face video. With a SAM2 checkpoint also the replacement inputs: the person's mask per frame (SAM2 tracking from body keypoints, grown) and the background video with the person cut out.

## Inputs

- **video** (`Video`): The driving clip (one person).
- **detector** (`ModelFile<annotator>`): yolov10m.onnx of the release's process_checkpoint.
- **pose_model** (`ModelFile<annotator>`): ViTPose-H whole-body (end2end.onnx, its tensor files beside it).
- **SAM2** (`ModelFile<sam>`, optional): Replacement mode: a SAM2 checkpoint (the release uses sam2_hiera_large.pt).
- **fps** (`Float`, default 30.0): The clip is brought down to this frame rate (a slower clip, or 0, keeps its own); the model was trained at 30.
- **mask_grow** (`Int`, default 3, advanced): Replacement mode: 7 x 7 dilations of the mask.
- **mask_grid** (`Int`, default 1, advanced): Replacement mode: the mask's box is split into this many columns and rows; each touched cell is filled.
- **device** (`String`, default auto, advanced)

## Outputs

- **pose_video** (`Video`)
- **face_video** (`Video`)
- **background_video** (`Video`)
- **mask_video** (`Video`)

Node type `graft.core@1.0/WanAnimatePreprocess`, category `conditioning/video`.
