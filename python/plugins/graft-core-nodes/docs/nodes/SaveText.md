# Save text

Write text to .txt files. With the saved files of Save image connected, each text goes beside its image with the same name (image_00001.png -> image_00001.txt), the caption sidecar training tools read; the first text is used for every image when there is only one; with a folder set they go there, under the images' names. Without files, the texts are written to the output folder as <prefix>_NNNNN.txt. overwrite replaces an existing file (in a folder set here, only one Graft wrote); append adds the text as a new line.

## Inputs

- **texts** (`List<String>`, optional): One text per image (Describe, Caption and Tag image give this).
- **text** (`String`, optional, default ""): One text, used when texts is not connected.
- **files** (`List<File<image/*>>`, optional): Saved images (Save image's files): the text files go beside them.
- **filename_prefix** (`String`, default graft_text): Name and optional sub-folders for texts without images.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **mode** (`String`, default overwrite)

## Outputs

- **files** (`List<File<text/plain>>`)

Node type `graft.core@1.0/SaveText`, category `text/io`.
