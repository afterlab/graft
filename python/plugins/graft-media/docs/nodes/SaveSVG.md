# Save SVG

Write an SVG to `<prefix>_NNNNN.svg` in the output folder; a file that is not valid SVG is refused.

## Inputs

- **file** (`File<image/svg+xml>`)
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.

## Outputs

- **file** (`File<image/svg+xml>`)

Node type `graft.media@1.0/SaveSVG`, category `image/io`.
