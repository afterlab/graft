# Load image

Read an image file. The mask comes from the painted mask file when there is one (painted or white = selected). Otherwise mask_from decides: 'alpha' returns the file's alpha (1 = opaque, 1 everywhere when the file has none), so a saved transparent PNG loads back as the same image and mask pair; 'selection' returns transparent = selected, empty when there is no transparency. AVIF, TIFF and 16-bit grayscale files load too (16-bit colour PNG and TIFF are read at 8 bits).

## Inputs

- **file** (`File<image/*>`)
- **mask_file** (`File<image/png>`, optional)
- **icc** (`String`, default convert to sRGB, advanced): convert to sRGB: a file with an embedded colour profile (AdobeRGB, Display P3, CMYK, ...) is converted so it looks the same as in other viewers. ignore: use the stored values as they are.
- **mask_from** (`String`, default alpha, advanced): alpha: the file's alpha as the mask (1 = opaque). selection: transparent pixels are selected.

## Outputs

- **image** (`Image`)
- **mask** (`Mask`)

Node type `graft.core@1.1/LoadImage`, category `image/io`.
