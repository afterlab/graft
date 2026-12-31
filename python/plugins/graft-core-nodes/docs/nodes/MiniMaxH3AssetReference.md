# MiniMax H3 references of an asset

Add a whole asset to a MiniMax H3 Ref2VA list: wire the Asset output of an Asset node, and every picture, video and sound of it becomes a reference, in its order. In the prompt, @name calls them by their numbers. Before a run Graft puts one MiniMax H3 reference node for each file in its place. At most 9 pictures, 3 videos, 3 audio clips and 12 references in all.

## Inputs

- **references** (`Opaque<graft.core.h3_references>`, optional): References to add to (none: a new list).
- **asset** (`Opaque<graft.asset>`): The Asset output of an Asset node.
- **video_sound** (`Bool`, default true): Condition on the sound of its videos too.

## Outputs

- **references** (`Opaque<graft.core.h3_references>`)

Node type `graft.core@1.0/MiniMaxH3AssetReference`, category `conditioning/video`.
