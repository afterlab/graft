# Dust (pictures or a text to a Sand3D program)

Sandflow's Dust writes a [Sand3D](sand3d.md) program, short editable Python with named parts and sizes in millimetres, for one photo
of an object, four views of a mesh, scan or render, or a text. Graft runs the program in the graft.sand3d pack, confined, and you get a
GLB for the mesh viewer, an OpenUSD layer and the program itself, which you can change and run again. Dust is a full fine-tune of
Qwen3.5 with its vision tower; Graft reads it with **Load LLM**. The nodes are in pack `graft-core-nodes` (family `dust`), category
3D > Dust; [SOURCE.md](../../python/plugins/graft-core-nodes/src/graft_core/families/dust/SOURCE.md) lists what came from where.

**Licence.** The weights are **CC BY-NC 4.0**<sup>NC</sup>: non-commercial use only, credit Sandflow. They are not gated. The programs
run on bpy (Blender as a Python module, GPL-3.0), which only graft.sand3d's own environment holds ([Sand3D](sand3d.md#licences-and-what-is-downloaded)).

## Files

All six are from `Sandflow/dust-research-v1-comfyui`: ComfyUI's single-file form, with the language model, the vision tower and
`lm_head` in one file. Graft offers each one by name, with its size and checksum from the repository's `SHA256SUMS`. They go in
`text_encoders/`.

| Download | File | Size | Notes |
|---|---|---|---|
| **Dust 9B (int8)** | `dust-research-v1-9b_int8_convrot.safetensors` | 9.47 GB | the templates' file: int8 with ConvRot rotation for the language model, the embeddings, `lm_head` and the vision blocks; the merger and patch embedding in bf16. Ran |
| Dust 9B (4-bit weights, 8-bit activations) | `dust-research-v1-9b_w4a8_gptq.safetensors` | 6.86 GB | header checked: Qwen3.5 9B with the vision tower |
| Dust 9B (bf16) | `dust-research-v1-9b_bf16.safetensors` | 18.8 GB | header checked |
| Dust 4B (int8) | `dust-research-v1-4b_int8_convrot.safetensors` | 4.58 GB | header checked |
| Dust 4B (bf16) | `dust-research-v1-4b_bf16.safetensors` | 9.08 GB | header checked |
| Dust 2B (bf16) | `dust-research-v1-2b_bf16.safetensors` | 4.43 GB | header checked |

Load LLM reads each one by its header: Qwen3.5 (`qwen3_5`), with the vision tower and its own `lm_head`. The Dust files are
offered only where a workflow names them, never for an open Qwen3.5 text-encoder slot such as MOSS-Image's.

## Nodes

- **Dust prompt** (`DustPrompt`) lays the prompt out as the model card does. First a one-line header in the card's key order: `task`,
  `lang`, `version` (`1.x.x`), `form` (`parts`: one function per part; `flat`: one solid built like a CAD feature tree) and
  `joints`, then the size, either `bbox` (min x y z, max x y z in millimetres, z up) or `largest_dimension` (millimetres), never both:
  both is an error that says so. After the system line `You are a Sandflow 3D model.` come up to four pictures (views A to D) or a text,
  never both. Each picture is put on white (its alpha, from Load image's mask, when connected) and fitted as Sandflow's `fit()` does:
  sides rounded to multiples of 32, then scaled down to at most 512 x 512 pixels. Outputs: the prompt, the pictures as Dust sees them,
  and the header.
- **Write Sand3D program** (`WriteSand3DProgram`) lets Dust write the program, shown on the node while it is written. Attempt 0 is
  greedy, so it writes the same program every run. Attempts 1, 2 and 3 sample at temperature 0.2, 0.4 and 0.6 with the seed, as the card
  advises when a program does not run, and later ones stay at 0.6. The longest program is 15,000 tokens (`max_tokens`, advanced). The
  `log` output and the run's log say which attempt it was, its temperature and seed, and how many tokens it wrote. An answer cut at
  `max_tokens` says so. The chat template has no `<think>` block: Dust answers with the program alone.
- **Check Sand3D program** (`CheckSand3DProgram`, pack graft.sand3d) runs a program as Run Sand3D program does, in the same confined
  process with the same limits, and says whether it builds (`runs`) and what it built or why it failed (`message`), without
  failing the run.

## Workflows

Each template loads **Dust 9B (int8)**, lays out the prompt, and writes and checks programs in a **Retry** node (graft.flow): one
attempt is Write Sand3D program and then Check Sand3D program, whose `runs` is the attempt's accept. The first program that runs goes
to **Run Sand3D program**, the mesh viewer and **Save Sand3D model** (GLB, `.usda` and `.py` under one number). After the last
attempt (**Attempts**, 4 by default) the last program goes on. Each attempt is in the run's log, and the Attempt preview shows the
accepted one.

| Template | Input | Interface |
|---|---|---|
| **Dust photo to 3D program** (`dust-image-to-3d`) | one photo (`examples/input/boot.jpg`, a boot of our own) | the photo, form, joints, largest dimension, attempts |
| **Dust four views to 3D program** (`dust-views-to-3d`) | four views at the card's angles (`examples/input/dust-gate-a.jpg` to `-d.jpg`: Sand3D's garden gate rendered by Graft's developers) | the four views, form, joints, largest dimension, attempts |
| **Dust text to 3D program** (`dust-text-to-3d`) | a description (a step stool) | the text, form, joints, largest dimension, attempts |

The example `examples/dust-laptop-joints.graft` asks for joints and gives the size as a bounding box: a laptop whose lid turns on
a hinge, which goes into the GLB's pivot node and the USD layer's revolute joint (not run before release).

Because the templates use graft.sand3d nodes, the first time one is prepared or run Graft lists the graft.sand3d environment
beside the Dust file and asks its bpy question ([Sand3D](sand3d.md#licences-and-what-is-downloaded)), as for any Sand3D workflow.

What makes a good input, from the card: one whole object, centred, on a plain light background, seen from three-quarters above.
Four views of a mesh: square, 512 x 512, the whole object on a plain light background, z up, azimuth measured from +x towards +y:
A 45, B 225, C 135 and D 315 degrees, at elevation +35.26, +35.26, -35.26 and -35.26 degrees. A text: what the object is, then what it
looks like, in English.

## What ran

Dust 9B (int8), with the template's nodes, on a 24 GB card:

| Run | Program | Peak memory of the node | Card limited to 12 GB |
|---|---|---|---|
| The card's guitar text | first attempt (greedy) runs: 38 parts, about 1,590 tokens | 8.5 GB | 8.5 GB, the same program |
| The card's guitar photo (one picture, 384 x 384) | first attempt runs: 63 parts, about 1,950 tokens | 8.6 GB | – |
| The template's four gate views | first attempt runs: 11 parts, about 570 tokens | 8.9 GB | – |

The file takes 7.95 GB on the card; the rest is the pictures and the cache of the answer. The text gives a dark grey double-cutaway
guitar with a light wooden neck, two pickups, knobs and strings, like the card's own picture. The photo gives a red body, a dark neck,
gold hardware, pickups and knobs, like the card's result for that photo. The gate views give two oak panels between posts. On the card
limited to 12 GB (torch and Graft's model manager held to that much) the whole model stayed on the card. A card with 8 GB needs the
4B int8 file: declared, not run.

Those runs were the nodes one after another, without the Retry node. As whole workflows:

- **Dust text to 3D program** ran whole with the model, its Retry node included: the first attempt was accepted (19 parts) and saved.
- The same workflow with `max_tokens` at 120, so that every answer is cut short, and 3 attempts: Retry ran all three, Check Sand3D program
  rejected each, and Run Sand3D program ended the run with the reason.
- **Dust photo to 3D program** and **Dust four views to 3D program** have not been run whole with the model, nor has the example
  `dust-laptop-joints`.
- No run has yet shown a later attempt mending a program that did not run.

## Limits

- Pictures or a text, not both, and at most four pictures.
- A program that runs is not always the object you meant: read the program, change a size or a part, and run it again with
  Run Sand3D program.
- Sampled attempts (above 0) depend on the seed; the first attempt does not.
- The weights are for non-commercial use.
