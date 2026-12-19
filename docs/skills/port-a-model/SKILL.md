---
name: port-a-model
description: Port a model (an official repository, a research release or weights already on disk) into a native Graft plugin, step by step, ending with an end-to-end check over MCP. Use when asked to add support for a new model, architecture or node family to Graft.
---

# Port a model to Graft

(An agent skill: copy or link this folder into your agent's skills folder.)

Follow [docs/porting-a-model.md](../../porting-a-model.md) from step 0 to step 14, in order. The plugin
guide [docs/plugins.md](../../plugins.md) explains every piece the steps use; the worked examples in
`examples/plugins/` (an image node, and a toy architecture with a loader, registry rule, sampler, LoRA and fp8 /
GGUF variants) are runnable references.

How to work:

1. Create the plugin outside the Graft checkout with `graft plugin new <publisher>.<name> --toolkit`, put it under git,
   and copy the checklist block from the end of docs/porting-a-model.md into the plugin's `PORTING.md`.
2. Do one step at a time. Run the step's check for real (a command, a run, an image you open) and tick it in
   `PORTING.md` with one line of evidence, or mark it `N/A` with the reason (no quantised file exists, the
   built-in registry rule already supports the file, ...). Never skip a step silently.
3. Never download weights, configs or packages without the user's approval; prefer files already on disk.
   Keep model code in the plugin (Python, behind the SDK); do not change the engine.
4. Install the finished plugin from its git repository (`graft plugin add <repo>`), then verify over MCP:
   `search_nodes`, `describe_node`, `open_graph`, `edit_graph`, `validate_graph`, `run`, `job_status`,
   `get_outputs`. Look at every output image and say what it shows.
5. Report the ticked checklist, the MCP transcript and the outputs you looked at. A step that could not be done
   is reported as not done, with the exact reason.
