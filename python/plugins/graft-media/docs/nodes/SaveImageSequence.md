# Save image sequence

Write the frames as frame-numbered files <prefix>.<number>.<ext> in the output folder (the prefix may name sub-folders), numbered from start_number with padding digits. Unlike Save image the numbers are exactly the ones asked for, so a sequence loaded with Load image sequence can be written back with the same numbers (give first_number as start_number). Existing files are never replaced unless overwrite is on (in a folder set here, only files Graft wrote). png and tiff can hold 16 bits per channel; an alpha mask (1 = opaque) makes png, tiff and webp files transparent (jpeg ignores it). Give a Video instead of images to write its frames.

## Inputs

- **images** (`Image`, optional)
- **video** (`Video`, optional): Used when images is not connected.
- **alpha** (`Mask`, optional): Transparency, 1 = opaque.
- **filename_prefix** (`String`, default graft_seq): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **format** (`String`, default png)
- **start_number** (`Int`, default 1001): Number of the first frame.
- **padding** (`Int`, default 4): Digits of the number (zero padded).
- **separator** (`String`, default ., advanced): Between the prefix and the number.
- **bit_depth** (`String`, default 8, advanced): 16 for png and tiff.
- **quality** (`Int`, default 90, advanced): jpeg and webp.
- **overwrite** (`Bool`, default false, advanced): Replace files that already exist. In a folder set here, only files Graft wrote.

## Outputs

- **first_file** (`File<image/*>`)
- **pattern** (`String`)
- **frame_count** (`Int`)
- **first_number** (`Int`)
- **last_number** (`Int`)

Node type `graft.media@1.0/SaveImageSequence`, category `image/io`.
