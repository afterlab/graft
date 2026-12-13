# Example: an image node

Worked example 1 of [docs/plugins.md](../../../docs/plugins.md#worked-example-1-an-image-node): the
`example.image` plugin with one node, `Vignette`. From the checkout, with a picture named `photo.png` in the
current folder:

```sh
graft plugin add --link --yes examples/plugins/hello-image
graft env sync example.image
graft run examples/plugins/hello-image/vignette.graft --set "n_load:file={\"path\": \"$PWD/photo.png\"}"
```
