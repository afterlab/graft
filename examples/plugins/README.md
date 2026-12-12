# Example plugins

The runnable examples of [docs/plugins.md](../../docs/plugins.md):

| Folder | Plugin | Shows |
|---|---|---|
| `hello-image/` | `example.image` | worked example 1: an image node (Vignette) |
| `toy-diffusion/` | `example.toy` | worked examples 2 and 3: a new architecture with a registry rule, a loader, a sampler with progress, previews and cancel, a LoRA, and fp8 / GGUF Q8_0 variants |

```sh
graft plugin add --link examples/plugins/hello-image
graft plugin add --link examples/plugins/toy-diffusion
python examples/plugins/toy-diffusion/tools/make_weights.py <models-dir>/toy   # in the plugins' environment
graft run examples/plugins/toy-diffusion/toy-basic.graft.json
```
