# Pose editor

Body poses as OpenPose keypoints, edited in the pose editor: drag joints over the background image, add, remove and mirror people, or load OpenPose JSON. While the pose is empty the linked keypoints (for example from OpenPose (DWPose)) pass through, and after a run the editor opens on them.

## Inputs

- **pose** (`String`, default ""): OpenPose keypoint JSON (canvas pixels); empty = the linked keypoints.
- **background** (`File<image/*>`, optional): The image the editor shows under the pose; a new pose takes its size.
- **keypoints** (`String`, optional): Detected keypoints (OpenPose JSON), used while the pose is empty.

## Outputs

- **keypoints** (`String`)
- **width** (`Int`)
- **height** (`Int`)
- **file** (`File<application/json>`)

Node type `graft.control@1.0/PoseEditor`, category `control/pose`.
