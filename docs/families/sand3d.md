# Sand3D (3D models from programs)

Pack `graft.sand3d` (`python/plugins/graft-sand3d`), category 3D > Sand3D. It runs **Sand3D programs**: short Python programs written
with [Sand3D](https://github.com/Sandflow-ai/sand3d) (Sandflow, Apache-2.0) that build a 3D model, or an object with moving parts, from
boxes, cylinders, profiles, booleans and joints. No model weights are involved: the program is the model. Sources and credits:
`graft_sand3d/SOURCE.md`.

## Licences, and what is downloaded

Sand3D runs on **bpy 5.2.5**, Blender as a Python module, which is licensed **GPL-3.0**. bpy is never part of Graft's installers and
never part of the first-run setup or of another pack's environment: the pack has an environment of its own (Python 3.13, `bpy` and
`sand3d` 1.7.0 from the pack's `uv.lock`, no PyTorch), and Graft builds it only for a user who wants Sand3D, when a workflow with
a Sand3D node is prepared or run, or with `graft env sync graft.sand3d`. Before it builds, Graft asks, every time (an earlier
"Allow" or remembered answer does not settle it), with a question like this one (the size is that of this platform's bpy wheel):

> graft.sand3d needs bpy 5.2.5 (Blender as a Python module, which Sand3D programs run on, 402.9 MB to download, licence GPL-3.0). It
> is downloaded only for the workflows that use graft.sand3d, into an environment of its own.

The download is about 430 MB on Linux (bpy is 403 MB), less on Windows and macOS; unpacked, the environment takes about 1 GB. The
first-run setup only notes that graft.sand3d is set up when a workflow uses it. A headless `graft run` of a Sand3D workflow without
the environment stops with the same question and asks for `graft env sync graft.sand3d` (which asks again, or `--yes`).

## Nodes

**Run Sand3D program** `RunSand3DProgram`

| Input | Notes |
|---|---|
| `program` | the program's text (`import sand3d as s3d`) |
| `form` | `auto` (default): a program with a top-level function is a **parts** program, its first function is called with its defaults and what it returns is the model; otherwise a **flat** program, whose top objects become one object named `object`. `parts` and `flat` choose by hand |
| `timeout_s` (240, advanced) | wall-clock limit; the program is stopped and the line it was on is named |
| `memory_mb` (6144, advanced) | memory limit of the program's process |

Outputs: `glb` (`File<model/gltf-binary>`, the model as Sand3D exports it: one node per part, materials, and for a program with
joints a pivot node per joint named after it, with the joint's type, axis and limits in its extras; the mesh viewer shows it), `usd`
(`File<model/vnd.usda>`, Sand3D's own OpenUSD export as `.usda` text: the part tree as Xforms and Meshes with rigid bodies, and the
joints as `PhysicsRevoluteJoint`, `PhysicsPrismaticJoint` and so on with their axis, bodies, frames and limits, for other tools such as
Isaac Sim or Omniverse), `parts` and `joints` (the names), and `log` (what the program printed, and a summary).

**Check Sand3D program** `CheckSand3DProgram` runs a program the same way, in the same confined process with the same limits, and gives
`runs` (true when it builds) and `message` (what it built, or the line it failed on) instead of failing the run: wired into a Retry
node's accept it tries another program until one runs, as the [Dust](dust.md) templates do.

**Save Sand3D model** `SaveSand3DModel` saves the GLB, the USD and the program beside each other with one number
(`gate_00001.glb`, `gate_00001.usda`, `gate_00001.py`) in the outputs folder or the `folder` given. The ordinary Save file node
saves either file too.

## Confinement

A program is untrusted code: it may come from a dataset, a shared workflow or an assistant. Before it runs, a static check reads it and
refuses what it does not allow, naming the line: imports other than `sand3d`, `math`, `random`, `numpy`, `mathutils` and a few
more pure modules, `open`, `eval`, `exec`, `__import__`, attribute names with double underscores, and Sand3D's own file
functions (`export` and file reading). It then runs in a process of its own with:

- **limits**: the time and memory inputs above, CPU time, a 512 MB limit on any file it writes, no core files, at most 4 CPU cores;
- **a runtime guard**: restricted builtins, a guarded `import` and `getattr`, and an audit hook that refuses opening files outside the
  job folder, sockets, starting processes, `os.system`, `ctypes` and removing files;
- **on Linux, bubblewrap** when it is installed (`bwrap`): no network (`--unshare-all`), the system read-only, and the job folder the
  only place it can write. Without bubblewrap the program runs with the check, the guard and the limits, and the log says so;
- **on Windows, a Job Object**: memory, CPU time, one process (no child processes) and no access to the desktop. Windows has no network
  block here: the static check and the audit hook refuse sockets.

A refused or failed program fails the node with the line (`line 5: ZeroDivisionError: division by zero`), and a program that runs out
of time names the line it was on. The tests run hostile programs (reading and writing files, sockets, starting processes, endless loops,
too much memory) and check each is stopped.

## Template and examples

- Template **Sand3D program to 3D model** (`assets/templates/sand3d-program.graft`): Sand3D's `gate.py` example (from Sand3D's docs,
  Apache-2.0): a garden gate with two leaves on hinges, 9 parts and 2 revolute joints, saved as GLB, USD and the program.
- Examples from Sandflow's datasets on Hugging Face, each **CC BY 4.0**, credit: Sandflow (the example's description names the row):

| Example | Dataset and row | Model |
|---|---|---|
| [`sand3d-nature-jelly-ear`](../../python/plugins/graft-sand3d/examples/sand3d-nature-jelly-ear.graft) | [Sandflow/sand3d-nature](https://huggingface.co/datasets/Sandflow/sand3d-nature), train row 32 (`nature-015b35c34eb3a1d69564`) | an angular jelly ear fungus, 6 parts |
| [`sand3d-cad-boss-plate`](../../python/plugins/graft-sand3d/examples/sand3d-cad-boss-plate.graft) | [Sandflow/sand3d-cad](https://huggingface.co/datasets/Sandflow/sand3d-cad), train row 13 (`zero-to-cad-3c1b0aab-e852-7a62-2f99-56e260777159`), from Zero-To-CAD (ADSKAILab, Apache-2.0) | a plate with bosses, a flat program |
| [`sand3d-articraft-yaw-module`](../../python/plugins/graft-sand3d/examples/sand3d-articraft-yaw-module.graft) | [Sandflow/sand3d-articraft](https://huggingface.co/datasets/Sandflow/sand3d-articraft), train row 41 (`articraft-rec_single_yaw_axis_module_152cfae7d0494b56843f3de34d50aa34`), from Articraft Data (Matt Zhou et al., CC BY 4.0) | a rotary module turning about a vertical axis, 32 parts and the revolute joint `frame_to_head` |

## Limits

- Sand3D writes OpenUSD as `.usda` text; it has no `.usdc` export. The pack's environment has no `pxr` (OpenUSD's Python API), so the
  file is checked by its text, not read back with OpenUSD.
- The GLB shows the parts at their rest pose; the mesh viewer does not move joints.
- macOS: the environment builds (bpy has macOS wheels), but there is no confinement beyond the check, the guard and the limits, and it has not
  been run.
- The parts and joints are those of Sand3D 1.7.0; a program written for a later Sand3D may use verbs this one lacks.

## Checked

The template and the three examples ran through `graft run` in an environment Graft built from the pack's lock, confined by bubblewrap,
and the GLBs were looked at in the mesh viewer. A one-hinge door program gives a GLB with the parts `door`, `frame` and `leaf` and the
pivot `hinge`, and a `.usda` with one `PhysicsRevoluteJoint "hinge"` between `door` and `leaf` with its axis and limits (110°). CI
builds the environment from the lock on Linux and Windows and runs the pack's tests in it.
