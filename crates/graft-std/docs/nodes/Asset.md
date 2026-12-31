# Asset

Files of an asset from the Assets tab: a picture, a video, a sound, a text or any file, or the whole asset for a node that takes one. The workflow keeps the version it was made with. Writing @name in a prompt does the same without a node.

## Inputs

- **asset** (`String`): The asset, by its name in this workflow.
- **Picture** (`String`, optional, default ""): Which picture it gives, by its label. Empty: the first one.
- **Video** (`String`, optional, default ""): Which video it gives, by its label. Empty: the first one.
- **Sound** (`String`, optional, default ""): Which sound it gives, by its label. Empty: the first one.
- **Text** (`String`, optional, default ""): Which text it gives, by its label. Empty: the first one.
- **File** (`String`, optional, default ""): Which file it gives, by its label. Empty: the first one.

## Outputs

- **Picture** (`Image`)
- **Video** (`Video`)
- **Sound** (`Audio`)
- **Text** (`String`)
- **File** (`File<*/*>`)
- **Asset** (`Opaque<graft.asset>`)

Node type `graft.std@1.0/Asset`, category `utils/assets`.
