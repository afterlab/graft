# Run Sand3D program

Run a Sand3D program (Sandflow's 3D modelling in Python over Blender's bpy) and get its object as a GLB, for the mesh viewer, with its named parts, colours, materials and joints, and as the OpenUSD layer (.usda) Sand3D writes, with the same part tree and joints, for other 3D tools. A 'parts' program defines its object in a function: the first function is called (Dust's programs end without the call). A 'flat' program builds at the top. The program runs in a throwaway process of its own: no network, a time and a memory limit, only sand3d, math, random, numpy and a few other computing modules may be imported, files and processes are refused, and it writes only into its job folder. A refusal or a failure names the line of the program.

## Inputs

- **program** (`String`): The Sand3D program (Python). A Markdown code fence around it is left out.
- **form** (`String`, default auto): parts: the first function builds the object and is called; flat: the program builds at the top; auto: told from the program.
- **time limit (s)** (`Int`, default 240, advanced): Wall-clock seconds the program may run; CPU time is limited to 4 times that plus 10 s.
- **memory limit (MB)** (`Int`, default 6144, advanced): Memory the program's process may reserve.

## Outputs

- **glb** (`File<model/gltf-binary>`)
- **usd** (`File<model/vnd.usda>`)
- **parts** (`List<String>`)
- **joints** (`List<String>`)
- **log** (`String`)

Node type `graft.sand3d@1.0/RunSand3DProgram`, category `3d/sand3d`.
