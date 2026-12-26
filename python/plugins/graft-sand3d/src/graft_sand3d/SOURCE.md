# Sand3D sources

**Sand3D** ([Sandflow-ai/sand3d](https://github.com/Sandflow-ai/sand3d), Apache-2.0) is a Python library that builds 3D models and
articulated objects from short programs on top of Blender. This pack does not vendor it: it depends on `sand3d==1.7.0` from PyPI (the
release tagged `v1.7.0`, commit `9b1e7c579788c2c41445a830764e47549ee5115f`; the wheel's sources were compared with the tag's `src/`
and are the same) and on `bpy==5.2.5`, Blender as a Python module (**GPL-3.0**), both only in the pack's own environment.

## Adapted from Sandflow-ai/comfyui-dust

The confinement comes from Sandflow's ComfyUI node pack [Sandflow-ai/comfyui-dust](https://github.com/Sandflow-ai/comfyui-dust)
(Apache-2.0, `LICENSE-apache-2.0` at the pack root, the same text as sand3d's) at commit `f8e4e27d0223bf06ceb3b13ec54a0f1e89e71abe`,
folder `execute/`. Each file says at its top what changed. ComfyUI itself is not used.

- `policy.py` (from `execute/policy.py`): the static check of a program before it runs (imports, names, attributes). The rules are
  unchanged.
- `sandbox.py` (from `execute/sandbox.py`): the worker process with CPU pinning, a clean environment, and bubblewrap on Linux
  (`--unshare-all`, read-only system, only the job folder writable). The switch is `GRAFT_SAND3D_SANDBOX` instead of
  `DUST_EXEC_SANDBOX`.
- `winjob.py` (from `execute/winjob.py`): the Windows Job Object (memory, CPU time, one process, UI limits). Unchanged.
- `color_bounds.py` (from `execute/color_bounds.py`): keeps material colours in range. Unchanged.
- `worker.py` (from `execute/worker.py`): the program's process: rlimits, the audit hook and guarded builtins. Graft's changes: the
  model is exported both as GLB and as sand3d's own OpenUSD (`.usda`, with its joints), the part and joint names are read from the GLB,
  a program that fails or runs out of time names its line, and a flat program's top objects are grouped as one `object`.
- `run.py` (from `execute/__init__.py`): the parent side (limits, the request, reading the result and log). `env.py`,
  `material_glb.py` and `requirements.lock` are not carried over: Graft builds the environment from this pack's `uv.lock`.

Graft's own: `nodes.py` (Run Sand3D program, Save Sand3D model) and the tests.

## Programs

- The template `assets/templates/sand3d-program.graft` holds `docs/examples/gate.py` from sand3d v1.7.0 (Apache-2.0), unchanged.
- The examples in `examples/` are one program each from Sandflow's datasets on Hugging Face, all **CC BY 4.0**, credit: Sandflow. The
  programs are as the rows hold them; the example's description names the row and the source the row itself credits.

| Example | Dataset (revision) | Row | Source the row credits |
|---|---|---|---|
| `sand3d-nature-jelly-ear.graft` | [Sandflow/sand3d-nature](https://huggingface.co/datasets/Sandflow/sand3d-nature) (`740f8e5971174df9652935adca632b113180302e`) | train, row 32, id `nature-015b35c34eb3a1d69564` | none (Sandflow's own) |
| `sand3d-cad-boss-plate.graft` | [Sandflow/sand3d-cad](https://huggingface.co/datasets/Sandflow/sand3d-cad) (`e67fb4cff2dd2ceda037c2511128c053e62ba523`) | train, row 13, id `zero-to-cad-3c1b0aab-e852-7a62-2f99-56e260777159` | Zero-To-CAD (ADSKAILab/Zero-To-CAD-1m), Apache-2.0, rewritten as a sand3d program |
| `sand3d-articraft-yaw-module.graft` | [Sandflow/sand3d-articraft](https://huggingface.co/datasets/Sandflow/sand3d-articraft) (`1d07bdac8b8206556ad506d10872ed23e702e37c`) | train, row 41, id `articraft-rec_single_yaw_axis_module_152cfae7d0494b56843f3de34d50aa34` | Articraft Data, Matt Zhou et al., CC BY 4.0, rewritten as a sand3d program |

Only these three rows were fetched (each program's text, a few KB), never the datasets. Each program's SHA-256 matches the row's
`program_sha256`.
