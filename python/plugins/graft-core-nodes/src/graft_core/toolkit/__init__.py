"""What a plugin may use of the core pack. Everything else in `graft_core` may change in any release.

Each module has two lists. The names in `__all__` are promised: they stay as they are in all of 0.1.x. Those in `PROVISIONAL` are there to
be used too, but the next models may change them, and the changelog then says so; `FamilySpec.lora` there means that field of the class.
`graft check` names the provisional ones a plugin uses.

A plugin names `graft.core` as a dependency and imports the module it needs; importing one does not import the others.

- `weights`: model files: what they hold, reading them, filling a module built without memory
- `descriptors`: the descriptor a loader node returns in its handle
- `attention`: one attention call that picks the fastest kernel the machine has
- `images`: images and masks as tensors, pictures and file bytes
- `saving`: where a node saves its files, and what it writes into them
- `audio`: levels, lengths, channels, rates and spectra of audio tensors
- `family`: registering a model family and its VAE, so the shared nodes serve it
- `text`: text encoders, image encoders and language models
- `lora`: which module each name of a LoRA file means, and running a patched model
- `sampling`: what a network adapter and a sampler extension are written with
- `video`: frame guides, a latent made from another, tiled and chunked VAE runs, the ffmpeg program
- `references`: reference images and videos a conditioning carries
- `onnx`: ONNX graphs as models of the model manager
- `svg`: SVG text as a model writes it: found, checked as XML, made a file of its own
- `cameras`: the pinhole cameras of a set of frames, as Solve cameras and the splat nodes pass them

`docs/contracts/README.md` has the promise."""
