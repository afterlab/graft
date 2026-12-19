# MiniMax H3 reference (Ref2VA)

Add one reference to a MiniMax H3 Ref2VA list: a picture (subject, style or scene; a batch adds one reference per picture), a video (motion and camera, with its own sound unless video sound is off) or an audio clip (voice or music; never alone). The order is the meaning: references are labelled Picture 1, Video 1, Audio 1 (numbered per kind, a video's sound labelled just before it) in the order they are added, and the prompt refers to them by those names. At most 9 pictures, 3 videos, 3 audio clips and 12 references in all; videos and sound are cut to the generated clip's length.

## Inputs

- **references** (`Opaque<graft.core.h3_references>`, optional): References to add to (none: a new list).
- **image** (`Image`, optional): A picture reference.
- **video** (`Video`, optional): A video reference (resampled to 24 fps, put on the H3 canvas of its own aspect).
- **audio** (`Audio`, optional): An audio reference (resampled to 32 kHz stereo).
- **video_sound** (`Bool`, default true): Condition on a video reference's sound too.

## Outputs

- **references** (`Opaque<graft.core.h3_references>`)
- **count** (`Int`)

Node type `graft.core@1.0/MiniMaxH3Reference`, category `conditioning/video`.
