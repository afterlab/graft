# What earlier releases hand to this one

Plugins as an earlier release built them, and [snapshots/](snapshots/README.md), the names, types and defaults that 0.1.x keeps. Workflows of the
alphas are in [crates/graft-std/tests/fixtures/alphas](../../../../crates/graft-std/tests/fixtures/alphas/README.md).

## Plugins

Each folder is a plugin with the `graft-plugin.json` that the SDK of its time built. The files are frozen: never rebuild a manifest with the
current SDK and never follow a change of the SDK in the source, that would defeat the test. `test_compat.py` takes every folder that has a
manifest. It loads the plugin the way the host does (the worker derives the declarations again and compares their hash with the one in
the manifest) and, when the folder has `tests/`, runs the plugin's own tests with the current SDK. `cargo xtask check-manifest` reads each
manifest with the host's types.

| Folder | Plugin id | Built with | Shape it stands for |
| --- | --- | --- | --- |
| `alpha7_image` | `graftext.compat_image` | 0.1.0-alpha.7 | an image loader like graft-heic: one `File<...>` input with an extension list and an image widget, select inputs, `Image` and `Mask` outputs, no `residency` input, a category label |
| `alpha7_speech` | `graftext.compat_speech` | 0.1.0-alpha.7 | a speech node like graft-diarize: `Audio`, a YAML `File`, bounded `Int`s, optional `List<Float>`, `residency_input()`, list outputs, a GPU node, a group of its own |
| `graft_heic` | `graftext.heic` | 0.1.0-alpha.7 | [graft-heic](https://github.com/afterlab/graft-heic) 0.1.1 as published, with a migration from its version 0.1.0; of its tests those that need no pillow-heif |
| `graft_diarize` | `graftext.diarize` | 0.1.0-alpha.7 | [graft-diarize](https://github.com/afterlab/graft-diarize) as published, with a Python environment of its own; its tests need no weights |

The two `alpha7_` plugins were written for this test. How their manifests were made: the SDK of tag `v0.1.0-alpha.7` (`git archive v0.1.0-alpha.7
python/graft-sdk/src`) on the `PYTHONPATH`, then `python -m graft build-manifest <folder>`.

**To add one** (a published plugin, or a sample plugin of a release): copy its `graft-plugin.json`, `pyproject.toml` and `src/` as they were
released, and those of its `tests/` that need neither a model file nor a package CI does not install. Nothing else has to change. A plugin
is imported once, so its id must not be taken by another folder.
