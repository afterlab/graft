# Example: an image node

Worked example 1 of [docs/plugins.md](../../../docs/plugins.md): the `example.image` plugin with one node,
`Vignette`.

```sh
graft plugin add --link examples/plugins/hello-image
graft run examples/plugins/hello-image/vignette.graft.json --input image=<a picture>
```
