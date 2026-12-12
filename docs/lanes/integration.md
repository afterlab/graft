# Integration lane notes

## X1a: merge of the lanes

Merged in order: core (with workers), nodes-image (with nodes), mcp, cli-light, media, app (with app-panels), app-media, firstlight. The control lane is merged separately.

- Conflicts: the engine outputs file (kept the core side), the core plugin manifest and pyproject (kept the integration side, manifest rebuilt), the UI crate manifest (app dependencies plus the media block).
- Seams fixed: size tokens for the empty media slots and the compare width (the token check rejects token multiples); the media and detect plugins now declare the core pack and the worker they import; the registry hashes manifest nodes with sorted keys, as the SDK does, because the GUI toolkit turns on insertion-ordered JSON maps for the whole build and every plugin looked stale at startup.
- Checked: workspace build, schemas (no drift), every plugin manifest rebuilt and accepted, every example and template graph accepted, token check, `graft nodes list` without warnings, `graft validate` on the SDXL example, a diagnostic graph run headless, and the app started with the real engine.

## X3: runtime, SDK, protocol and VRAM control

- VRAM control: `graft.std` FreeVRAM (`utils/memory`, value passthrough; offload, unload or trim to a target free size; never cached, and the nodes after it keep their cache keys) and UnloadModel (unloads exactly the wired models once every other node using them has finished). Both run in the engine; Free VRAM waits for the GPU and logs the VRAM freed, free before and after and the models that moved, and both record run info for the node hover card (`JobSnapshot.info`).
- Residency: `residency` input (auto, keep loaded, unload after use) through the SDK helper `lx.residency_input()` / `lx.with_residency()`; Load checkpoint has it, the other loaders follow in the categories package. Kept models survive later runs, are skipped by Free VRAM and keep their worker from the idle shutdown; unload after use is done by the engine after the last node that used the models.
- Memory API for the app: `model_state` (VRAM, RAM, resident models with tier, size, in use and residency, pinned host memory), `free_vram`, `unload_all`, `unload_model`, and the `memory` event; `graft run --logs` prints the picture when it changes.
- Out of memory: `use(workspace=)` and an auto headroom of a quarter of the card move idle models off the GPU before a call; VAEDecode passes its activation estimate; auto picks gpu or sequential offload (joined models that do not fit together go sequential); the emulated card size also caps torch's allocator. Pinned host memory from group offloading is released on unload, hook removal and after every task, counted against the RAM budget, and diffusers group offloading pins per group.
- Worker and SDK: file values keep mime and metadata both ways (video and audio value metadata), approved pickle files reach nodes as `ctx.approved_models`, CUDA is initialised before the first task, `w.video()`, `w.audio()`, `w.text_file()`, `views.compare()`, `category_labels` in manifests and node specs, and the manifest hash no longer depends on declaration or import order (SDK, worker and registry).
- Checked with real runs: FLUX → Free VRAM → SDXL in each mode, Unload Model, the three residencies across two jobs, media outputs with size and duration, an approved custom detector, a CPU node first on a GPU worker, hash order with an out-of-order import, repeated sequential offload runs with flat memory, and 8 / 12 GiB emulated cards (SDXL hires with a 1344x1728 decode, FLUX GGUF) without an out-of-memory retry.

## X1b: merge of the control lane

- Merged the control lane (ControlNet and IP-Adapter for SDXL and FLUX.1, the three control example graphs, the worker-side hook stand-ins and the CT4 to CT6 gates) with the product names applied to everything it brought in.
- The duplicate `meta` field of the stub engine's output record (E0062) is resolved by keeping the one that carries mime, width and height.
- The control plugin manifest was rebuilt (8 nodes) and every plugin manifest, schema, example and template graph checks without drift or errors; `graft validate` accepts the three control examples (only missing-model warnings for the placeholder file names).
