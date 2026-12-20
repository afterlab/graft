# Load RelayVSR decoder

Read the RelayVSR decoder (the small streaming network, x4 or x2 as its file says). auto computes in bf16 on a GPU (the release's precision) and fp32 on a CPU-only machine.

## Inputs

- **file** (`ModelFile<vae>`)
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **decoder** (`Model<relayvsr_decoder>`)

Node type `graft.restore@1.0/LoadRelayVSRDecoder`, category `loaders/restore`.
