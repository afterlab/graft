# Remove background

Cut the subject out of a picture with BiRefNet. `mask` mode gives a hard mask (probability above `threshold`); `matte` mode keeps the soft alpha, with hair-level detail from the matting and high-resolution files. The Mask is the alpha channel: feed it to Save Image's alpha input for a transparent PNG. With `refine_foreground` the Image output has the colours of the old background taken out of the edges (straight, not premultiplied); otherwise it is the input picture. Use `resolution` 1024 for the general and matting files and 2048 for the high-resolution file.

## Inputs

- **image** (`Image`)
- **BiRefNet** (`ModelFile<matting>`)
- **mode** (`String`, default matte): mask: hard edge at the threshold. matte: soft alpha.
- **threshold** (`Float`, default 0.5): The cut-off of `mask` mode; `matte` ignores it.
- **refine_foreground** (`Bool`, default false): Replace the edge colours with an estimate of the foreground so a new background shows no halo.
- **resolution** (`Int`, default 1024, advanced): The side the network sees (a multiple of 32). The result is scaled back to the picture's size.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **mask** (`Mask`)
- **image** (`Image`)

Node type `graft.detect@1.0/RemoveBackground`, category `detail/detect`.
