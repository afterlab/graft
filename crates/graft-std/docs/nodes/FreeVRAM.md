# Free VRAM

Passes its value on after freeing VRAM: models not in use (and not kept loaded) leave the GPU, then the GPU cache is emptied. Wire it between stages (decode the FLUX image, Free VRAM, then the SDXL stage). Freed and remaining VRAM go to the log and the node's run info.

## Inputs

- **value** (`T`): Any value; passed on unchanged.
- **mode** (`String`, default offload): offload: models move to RAM (quick to bring back). unload: models leave the worker. trim: offload the least recently used models until the target is free.
- **Target Free (GB)** (`Float`, default 8.0, advanced): trim only: VRAM to have free afterwards.

## Outputs

- **value** (`T`)

Node type `graft.std@1.0/FreeVRAM`, category `utils/memory`.
