# Example plugins

The runnable examples of [docs/plugins.md](../../docs/plugins.md):

| Folder | Plugin | Shows |
|---|---|---|
| `hello-image/` | `example.image` | worked example 1: an image node (Vignette) |
| `toy-diffusion/` | `example.toy` | worked examples 2 and 3: a new architecture with a registry rule, a loader, a sampler with progress, previews and cancel, a LoRA, and fp8 / GGUF Q8_0 variants |

From the checkout:

```sh
graft plugin add --link --yes examples/plugins/hello-image
graft plugin add --link --yes examples/plugins/toy-diffusion
```

The guide shows how to make the toy model's weight files and run each example.
