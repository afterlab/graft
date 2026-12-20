# Example: a video node

Worked example 4 of [docs/plugins.md](../../../docs/plugins.md#worked-example-4-a-video-of-any-length): the `example.video` plugin
with one node, **Scene cuts**. It reads a video piece by piece with `open_video` of `graft_core.toolkit.video`, so a clip of an hour takes no more
memory than one of a minute.

From the checkout, with a video named `clip.mp4` in the current folder:

```sh
graft plugin add --link --yes examples/plugins/hello-video
graft env sync example.video
graft run examples/plugins/hello-video/scenes.graft --set 'n_load:file={"path": "clip.mp4"}'
```
