# Unload model

Unloads exactly the models wired in (VRAM and RAM) once every other node that uses them has finished, then passes the trigger on. Models kept loaded are unloaded too: this is an explicit request.

## Inputs

- **trigger** (`T`): Passed on once the models are unloaded; orders what comes next.
- **Model** (`M`, optional): A model handle to unload.
- **Text encoder** (`C`, optional): A model handle to unload.
- **VAE** (`V`, optional): A model handle to unload.
- **Other** (`O`, optional): A model handle to unload.

## Outputs

- **trigger** (`T`)

Node type `graft.std@1.0/UnloadModel`, category `utils/memory`.
