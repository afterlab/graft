# Integration lane notes

## X1a: merge of the lanes

Merged in order: core (with workers), nodes-image (with nodes), mcp, cli-light, media, app (with app-panels), app-media, firstlight. The control lane is merged separately.

- Conflicts: the engine outputs file (kept the core side), the core plugin manifest and pyproject (kept the integration side, manifest rebuilt), the UI crate manifest (app dependencies plus the media block).
- Seams fixed: size tokens for the empty media slots and the compare width (the token check rejects token multiples); the media and detect plugins now declare the core pack and the worker they import; the registry hashes manifest nodes with sorted keys, as the SDK does, because the GUI toolkit turns on insertion-ordered JSON maps for the whole build and every plugin looked stale at startup.
- Checked: workspace build, schemas (no drift), every plugin manifest rebuilt and accepted, every example and template graph accepted, token check, `leaxer nodes list` without warnings, `leaxer validate` on the SDXL example, a diagnostic graph run headless, and the app started with the real engine.
