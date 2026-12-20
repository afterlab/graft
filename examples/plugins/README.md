# Example plugins

The runnable examples of [docs/plugins.md](../../docs/plugins.md):

| Folder | Plugin | Shows |
|---|---|---|
| `hello-image/` | `example.image` | worked example 1: an image node (Vignette), and one whose outputs follow a setting (Split tones) |
| `toy-diffusion/` | `example.toy` | worked examples 2 and 3: a new architecture with a registry rule, a loader that reads its header with the toolkit, a sampler with progress, previews and cancel, a LoRA, and fp8 / GGUF Q8_0 variants; a sampler for the list of Graft's Sampler node |
| `hello-video/` | `example.video` | worked example 4: a node that reads a video of any length piece by piece (Scene cuts) |

From the checkout:

```sh
graft plugin add --link --yes examples/plugins/hello-image
graft plugin add --link --yes examples/plugins/toy-diffusion
graft plugin add --link --yes examples/plugins/hello-video
```

The guide shows how to make the toy model's weight files and run each example.

The plugins import only `graft` and `graft_core.toolkit`, pass `python -m graft check`, and have tests that run on the CPU, without
the window and without a model download. From a plugin's folder, with the Python of its environment:

```sh
PYTHONPATH=src python -m unittest discover -s tests
python -m graft check .
```
