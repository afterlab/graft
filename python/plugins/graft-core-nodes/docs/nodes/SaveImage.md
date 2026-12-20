# Save image

Write every image of the batch to the output folder as `<prefix>_NNNNN.<format>`. The prefix may use tokens: %date% or %date:yyyy-MM-dd%, %time%, %seed%, %model%, %lora%, %width%, %height%, %node:<title>.<input>% and %counter% (where the number goes; without it the number follows an underscore). PNG files embed the run manifest and the graph (iTXt chunks graft.manifest and graft.graph); with metadata graft+a1111 the settings also go into the A1111 'parameters' text (png chunk; EXIF comment in webp and jpeg, which carry no workflow). An alpha mask (1 = opaque) makes png and webp files transparent; jpeg cannot hold it and ignores it. png and tiff can be written with 16 bits per channel (bit_depth 16); dpi sets the print resolution (not webp or avif); icc_profile srgb tags the file with an sRGB profile; tiff and avif are also available (avif needs a Pillow build with AVIF).

## Inputs

- **images** (`Image`)
- **filename_prefix** (`String`, default graft): May name sub-folders (a/b/name); only plain names are used. Tokens: %date:yyyy-MM-dd%, %time%, %seed%, %model%, %lora%, %width%, %height%, %counter%, %node:<title>.<input>%.
- **folder** (`String`, default ""): Where to save. Empty: the outputs folder (the project's, else the one in Preferences). A relative folder is inside it, and a missing one is made. In a folder set here, files Graft did not write are never replaced.
- **format** (`String`, default png)
- **quality** (`Int`, default 95, advanced): webp, jpeg and avif quality (100 = lossless webp).
- **bit_depth** (`String`, default 8, advanced): Bits per channel. 16 is for png and tiff; other formats stay at 8.
- **dpi** (`Int`, default 0, advanced): Print resolution stored in the file; 0 stores none.
- **icc_profile** (`String`, default none, advanced): srgb: embed an sRGB colour profile so other viewers show the same colours. none: no profile (viewers assume sRGB).
- **alpha** (`Mask`, optional): Transparency, 1 = opaque. Saved in png and webp; ignored for jpeg.
- **metadata** (`String`, default graft+a1111, advanced): graft: the workflow chunks of a png only. graft+a1111: also the A1111 'parameters' text (prompt, Steps, Sampler, CFG scale, Seed, Size, Model hash, LoRA hashes). none: no run data in the file.
- **ai_label** (`Bool`, default false, advanced): Mark the file as AI generated (IPTC digital source type: trained algorithmic media, in XMP).
- **content_credentials** (`String`, default off, advanced): Add a C2PA content credentials manifest. unsigned: signed with a throwaway key that readers show as an unknown signer. signed: signed with the certificate and key files below. Adds the AI-generated label.
- **credentials_cert** (`String`, default "", advanced): PEM certificate chain file for signed content credentials.
- **credentials_key** (`String`, default "", advanced): PEM private key file for signed content credentials.

## Outputs

- **files** (`List<File<image/*>>`)

Node type `graft.core@1.2/SaveImage`, category `image/io`.
