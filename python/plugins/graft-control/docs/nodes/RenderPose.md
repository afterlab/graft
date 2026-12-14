# Render Pose

Draw OpenPose keypoints as a control map for OpenPose ControlNets: coloured body limbs, hands and face points on black. A batch of keypoints gives a batch of maps.

## Inputs

- **keypoints** (`String`, default ""): OpenPose keypoint JSON (one object, or an array for a batch).
- **width** (`Int`, default 0): Map width; 0 = the keypoints' canvas width.
- **height** (`Int`, default 0): Map height; 0 = the keypoints' canvas height.
- **body** (`Bool`, default true): Draw the body skeleton.
- **hands** (`Bool`, default true): Draw the hands.
- **face** (`Bool`, default true): Draw the face points.

## Outputs

- **map** (`Image`)

Node type `graft.control@1.0/RenderPose`, category `control/pose`.
