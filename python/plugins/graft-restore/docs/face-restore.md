# Face restoration (GFPGAN v1.4 and RestoreFormer++)

**Restore faces** finds every face in a picture, repairs each one with a small network and puts it back. It is one pass per face with
no prompt and no sampling, so it is quick. Use it on old or blurred photos, on small faces in a generated picture, or after an
upscale. Pack `graft.restore` (`python/plugins/graft-restore`), category Restoration > Faces.

## Files

| Declared model | File | Size | Folder | Licence |
|---|---|---|---|---|
| `gfpgan-v1-4` | `GFPGANv1.4.pth` (TencentARC/GFPGAN) | 349 MB | `facerestore_models/` | Apache-2.0 |
| `restoreformer-plus-plus` | `RestoreFormer++.ckpt` (wzhouxiff/RestoreFormerPlusPlus) | 294 MB | `facerestore_models/` | Apache-2.0 |
| `yunet-2023mar` | `face_detection_yunet_2023mar.onnx` (OpenCV Zoo) | 0.2 MB | `annotators/` | MIT |

Graft offers them on the node that misses them. The two networks are pickles: Graft never opens one to find out what it is, so a file
you add yourself goes into the folder named here. They are read weights-only, so a file cannot run code.

## Node

**Restore faces** (`RestoreFaces`)

| Input | Notes |
|---|---|
| `image` | a picture or a batch; each picture is done by itself |
| `model` | GFPGAN v1.4 or RestoreFormer++ |
| `face_detector` | the YuNet file |
| `fidelity` (0) | how much of the original face to keep: 0 is the network's face, 1 the original |
| `upscale` (1) | resizes the whole picture (bicubic) and puts the faces in at the new size, 0.25 to 8 |
| `only_center_face` (off) | only the face nearest the middle |
| `paste_blend` (1) | strength of the faces that are put back |

Output: `image`. A picture without a face passes through unchanged, with a warning in the log.

## How it works

YuNet finds the faces and five points on each (eyes, nose, corners of the mouth). Each face is turned and scaled to the 512 x 512
position both networks were trained on, restored, and put back through the same transform with a soft edge.

## Workflows

- Template **Face restoration of a photo** (`assets/templates/face-restore.graft`): a photo made soft and blocky on purpose. Pick
  RestoreFormer++ in its face model list to compare.
- `python/plugins/graft-restore/examples/sdxl-face-restore.graft`: an SDXL portrait made small and large again, restored by both
  networks and saved next to the blurred one.

## Limits

- The networks work at 512 x 512. A face larger than that in the picture comes back softer than it was: raise `fidelity`, or leave it
  alone.
- A restored face is a likely face, not a recovered one. Fine marks and the look of the eyes can change; `fidelity` brings the original
  back in.
- Only the faces change. `upscale` enlarges the rest without adding detail; for that use [SeedVR2](seedvr2.md) or an upscale model first.
- Freckles and fine skin texture are often smoothed away, by GFPGAN more than by RestoreFormer++.
- In a clip every frame is restored by itself, so a face can flicker. For video use SeedVR2 or [RelayVSR](relayvsr.md).

## Measured

On a 24 GB card, with a close portrait, a half-length portrait, a group of four faces and a picture without a face, all generated:
0.3 to 0.5 s per picture with GFPGAN v1.4 and 0.4 to 0.6 s with RestoreFormer++, loading included. The worker's peak on the card was 1.9 GB,
also with a 12 GB budget. No pasted edge was visible, also on a face that reaches past the edge of the picture. With `upscale` 2 and
`fidelity` 0.5 a 1024 px portrait came out at 2048 px. The same input gives the same result every time.
