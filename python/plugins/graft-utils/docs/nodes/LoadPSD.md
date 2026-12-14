# Load PSD

Read a .psd file into its pixel layers, top layer first: the RGB image of each layer, its alpha (1 = opaque), its name and its position on the canvas. Groups and adjustment layers are skipped. A file without layers gives its flattened image as one layer. 8 and 16 bit RGB or grayscale files load; layer sizes can differ, so use the offsets to place them.

## Inputs

- **file** (`File<image/vnd.adobe.photoshop>`)

## Outputs

- **layers** (`List<Image>`)
- **alphas** (`List<Mask>`)
- **names** (`List<String>`)
- **offsets_x** (`List<Int>`)
- **offsets_y** (`List<Int>`)
- **width** (`Int`)
- **height** (`Int`)
- **count** (`Int`)

Node type `graft.utils@1.0/LoadPSD`, category `image/io`.
