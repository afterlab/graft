# Lane control — notes

Owned by lane control: `python/plugins/leaxer-control` (plugin `leaxer.control`), the group contract
[control-media.md](../contracts/control-media.md) and plan [control-media-plan.md](control-media-plan.md).
Each package agent appends one section: what was built, evidence under `$LEAXER_EVIDENCE_DIR/<package>/`,
deviations, inbox requests handled, open items.

## Scoping — control and media group (2026-12-12)

Built: the contract (nodes and ports of `leaxer.control`, `leaxer.media` and two `leaxer.std` previews,
type decision for video/audio, model kinds and detection rules, conditioning `control` / `ip_adapter`
extras, file metadata keys, preview encodings, the value-summary format, three widget kinds and
`NodeSpec.view`, ffmpeg discovery, the sampler extension seam, the UI media module API) and the plan
(packages CT1–CT7, MD1–MD3, AM1–AM5 with evidence, sizes, models; requirement trace; risks).

Decisions:
- Video in a graph = `Image` batch + `fps`; video/audio on disk = `File<video/*>` / `File<audio/*>`; the
  declared `Audio`/`Video` value types stay product scope (contract §2).
- ControlNet and IP-Adapter ride on conditioning entries (`extras`), applied by sampler extensions that
  lane nodes hosts; model files are `ModelFile<kind>` inputs whose detected arch binds `A`, so wrong-family
  wiring is refused while editing. No new opaque or model-handle types.
- `PreviewText` / `PreviewAny` are Rust nodes in `leaxer.std` (R§4: primitive graphs never start Python).
- Compare mode is a node input (persisted, agent-settable); wipe position and playback are view state.

Inbox requests sent (2026-12-12): nodes (sampling extension hook, `percent_to_sigma`, Sampler `region`),
nodes-image (tile and crop regions), core (registry rules, widgets + `NodeSpec.view`, output meta and
`NodeOutputs`, `PreviewText` / `PreviewAny`, types.md line, `[media]` config), workers (SDK widgets and
views, file meta across the boundary, ffmpeg env), app (node-body media slot, widgets, socket hues,
ffmpeg setting), app-panels (Outputs routing, onion skin, video compare); pointers in media and app-media.

Evidence: none (scoping only; no code, no model run). Observed while scoping: the extra model root's
download marker was absent (annotators, CLIP vision and one FLUX ControlNet still incomplete; the SDXL
ControlNets and SDXL IP-Adapter files were present), so CT1 writes code first and runs its gate after the
marker appears. The core environment has diffusers 0.43 with `ControlNetUnionModel`,
`FluxControlNetModel`, the FLUX transformer's `controlnet_block_samples` / `controlnet_blocks_repeat`
and the UNet's residual inputs; it has neither OpenCV nor onnxruntime (CT1/CT2 add them to the plugin).
The system has an ffmpeg build with libx264, libvpx-vp9, AAC and Opus encoders.

Open items: every package of the plan; the seams above.
