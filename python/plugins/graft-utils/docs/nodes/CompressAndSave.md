# Compress and save

Save every image of the batch to the output folder as `<filename>_NNNNN.<ext>` in JPEG, PNG or WebP. Quality is 1-100: JPEG and WebP quality (WebP is lossless from 95), for PNG it sets the compression effort (100 = fastest and largest, the pixels are never changed). PNG files embed the run manifest and graph like Save image. Reports every file with its size.

## Inputs

- **images** (`Image`)
- **filename** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **format** (`String`, default jpeg)
- **quality** (`Int`, default 90)

## Outputs

- **files** (`List<File<image/*>>`)
- **report** (`String`)

Node type `graft.utils@1.0/CompressAndSave`, category `image/io`.
