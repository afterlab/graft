# Save layers as PSD

Write a list of RGBA layers (for example from Qwen-Image-Layered decode) to a .psd file, one pixel layer each, top layer first, with the names you give. Pass the layers' alphas when the images carry only RGB. Offsets place layers of different sizes on the canvas; without them every layer sits at the top left. The canvas is the largest extent unless you set a size. Opens in Photoshop, Krita, GIMP, Affinity and Photopea.

## Inputs

- **layers** (`List<Image>`): Top layer first.
- **alphas** (`List<Mask>`, optional): One alpha per layer (1 = opaque); overrides any alpha in the images.
- **names** (`List<String>`, optional): Layer names; missing ones become 'Layer N'.
- **offsets_x** (`List<Int>`, optional, advanced)
- **offsets_y** (`List<Int>`, optional, advanced)
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **width** (`Int`, default 0, advanced): Canvas width; 0 = fit the layers.
- **height** (`Int`, default 0, advanced): Canvas height; 0 = fit the layers.

## Outputs

- **file** (`File<image/vnd.adobe.photoshop>`)
- **report** (`String`)

Node type `graft.utils@1.1/SaveLayersPSD`, category `image/io`.
