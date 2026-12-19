# Compatibility fixtures: plugins as an earlier release built them

Each folder is a small outside plugin (written for this test, not copied from a published one) with the `graft-plugin.json`
that the **0.1.0-alpha.7** SDK built for it. The manifest files are frozen: never rebuild them with the current SDK, that
would defeat the test. `test_compat.py` loads each plugin the way the host does (the worker re-derives the declarations and
compares their hash with the one the host stored from the manifest).

| Folder | Plugin id | Shape it stands for |
| --- | --- | --- |
| `alpha7_image` | `graftext.compat_image` | an image loader like graft-heic: one `File<...>` input with an extension list and an image widget, select inputs, `Image` and `Mask` outputs, no `residency` input, a category label |
| `alpha7_speech` | `graftext.compat_speech` | a speech node like graft-diarize: `Audio`, a YAML `File`, bounded `Int`s, optional `List<Float>`, `residency_input()`, list outputs, a GPU node, a group of its own |

How the frozen manifests were made: the SDK of tag `v0.1.0-alpha.7` (`git archive v0.1.0-alpha.7 python/graft-sdk/src`) on the
`PYTHONPATH`, then `python -m graft build-manifest <folder>`.

## Snapshots

Later in 0.1.0, after the SDK renames, two snapshot tests are added **here**, next to this file:

- `snapshots/sdk_signatures.json`: every signature in `graft.__all__` and the toolkit; a removed or changed line fails.
- `snapshots/nodes/<pack>.json`: every built-in node's ports against the last tag; a changed port without a version bump fails.

The folder `snapshots/` does not exist yet; nothing reads it.
