# Example: a new model architecture

Worked examples 2 and 3 of [docs/plugins.md](../../../docs/plugins.md#worked-example-2-a-new-model-architecture):
the `example.toy` plugin brings the toy architecture `toydiff` (a pixel-space denoiser with fixed weights) with

- a registry rule (`[[tool.graft.model_rules]]` in `pyproject.toml`) for its weight files and its LoRA files,
- `LoadToyModel`: a `ModelFile<toy_denoiser>` loader with a registered model loader and the residency input,
- `ToySample`: the model manager's `use()`, `step_callback` progress, live previews (`preview_matrices.json`) and cancel,
- `LoadToyLoRA`: a LoRA carried in the model descriptor and applied as a side path for one call,
- `example.toy/midpoint`: a sampler for the list of Graft's Sampler node, which works with every model ([docs](../../../docs/plugins.md#a-sampler-of-your-own)),
- bf16, fp8 e4m3fn and GGUF Q8_0 weight files, kept in their storage format by the loader.

From the checkout (`tools/make_weights.py` writes the four files; nothing is downloaded):

```sh
graft plugin add --link --yes examples/plugins/toy-diffusion
graft env sync example.toy
PY=$(graft env status --json | jq -r '.environments[] | select(any(.plugins[]; .name == "example.toy")) | .python')
"$PY" examples/plugins/toy-diffusion/tools/make_weights.py "${GRAFT_DATA_DIR:-$HOME/.local/share/graft}"/models/toy
graft models scan
graft models list --kind toy_denoiser
graft run examples/plugins/toy-diffusion/toy-basic.graft
```

`toy-lora.graft`, `toy-quant.graft` and `toy-cancel.graft` run the same way.
