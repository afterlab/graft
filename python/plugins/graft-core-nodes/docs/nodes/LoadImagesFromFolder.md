# Load images from folder

Read the images of a folder (PNG, JPEG, WebP, BMP, GIF, TIFF) as lists, one item per file, so downstream nodes run once per image. Images of different sizes stay a list. The masks mark transparent pixels as selected (the 'selection' mode of Load Image). Sort by name, natural order (img2 before img10), modified time or a seeded shuffle; start skips files and limit caps the count (0 = all). For the numbered frames of a clip, use Load image sequence.

## Inputs

- **folder** (`String`, default ""): The folder to read. A relative one is inside the workflow's folder.
- **glob** (`String`, default *): File name pattern, for example *.png or portrait_*.
- **sort** (`String`, default natural)
- **seed** (`Seed`, default {"mode": "fixed", "value": 0}): Order for sort = random.
- **start** (`Int`, default 0): Files to skip after sorting.
- **limit** (`Int`, default 0): Most files to load; 0 loads all.
- **recursive** (`Bool`, default false): Also read the sub-folders.

## Outputs

- **images** (`List<Image>`)
- **masks** (`List<Mask>`)
- **filenames** (`List<String>`)
- **count** (`Int`)

Node type `graft.core@1.0/LoadImagesFromFolder`, category `image/io`.
