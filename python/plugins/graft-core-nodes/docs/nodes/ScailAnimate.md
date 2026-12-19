# SCAIL-2 animate

Conditioning for SCAIL-2 on both prompts: the character of reference_image moves as pose_frames shows (frames of the driving clip itself with driving_person, SCAIL-2's recommended way, or a pose render such as OpenPose (DWPose)). Masks tie the character to the motion: character_mask marks the character on the reference picture and driving_person the person on every driving frame (both from Remove background). Or wire colour-coded pictures, one colour per character: reference_mask and driving_mask (white background shows, black does not). Without a driving mask the drawn pose is used. replace: put the character into the driving clip instead of the driving clip's motion into the picture (pose_frames is the driving clip and driving_person the person to replace). Sides are multiples of 32.

## Inputs

- **positive** (`Conditioning<wan21>`)
- **negative** (`Conditioning<wan21>`)
- **VAE** (`Vae<wan21>`)
- **reference_image** (`Image`)
- **pose_frames** (`Image`): The driving clip's frames (with driving_person) or pose pictures of it, one per frame; fewer than frames: the last one is held.
- **CLIP vision** (`ModelFile<clip_vision>`): CLIP ViT-H/14 (clip_vision_h): the reference picture's features.
- **character_mask** (`Mask`, optional): The character on the reference picture (from Remove background or a segmenter).
- **driving_person** (`Mask`, optional): The person on each frame of the driving clip (from Remove background on its frames), when pose_frames is the clip itself.
- **reference_mask** (`Image`, optional, advanced): Colour-coded reference mask (overrides character_mask).
- **driving_mask** (`Image`, optional, advanced): Colour-coded driving mask frames (overrides driving_person; default: the pose in blue).
- **extra_references** (`Image`, optional, advanced): More pictures of the character(s) (other views), each with its mask in extra_masks or extra_reference_masks.
- **extra_masks** (`Mask`, optional, advanced): The character on each extra reference picture (as character_mask).
- **extra_reference_masks** (`Image`, optional, advanced): Colour-coded masks of the extra reference pictures, one per picture (overrides extra_masks).
- **history** (`Image`, optional, advanced): Long clips: the previous segment's decoded frames; its last overlap frames start this segment unchanged.
- **overlap** (`Int`, default 5, advanced): History frames shared with the previous segment (4n+1).
- **pose_start** (`Int`, default 0, advanced): First frame of pose_frames and its masks for this segment (long clips: previous pose_start + frames - overlap).
- **replace** (`Bool`, default false): Put the character into the driving clip, in place of its person.
- **width** (`Int`, default 832)
- **height** (`Int`, default 480)
- **frames** (`Int`, default 81): Pixel frames (4n+1).
- **batch** (`Int`, default 1, advanced)

## Outputs

- **positive** (`Conditioning<wan21>`)
- **negative** (`Conditioning<wan21>`)
- **latent** (`Latent<wan21>`)

Node type `graft.core@1.1/ScailAnimate`, category `conditioning/video`.
