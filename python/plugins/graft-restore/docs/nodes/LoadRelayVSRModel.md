# Load RelayVSR model

Read the RelayVSR reference model (Wan 2.2 TI2V-5B adapted for super-resolution, x4 or x2) from a single file that carries its prompt embedding. int8 files keep their storage; auto computes in bf16 on a GPU and fp32 on a CPU-only machine.

## Inputs

- **file** (`ModelFile<diffusion_model>`)
- **dtype** (`String`, default auto, advanced)
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **model** (`Model<relayvsr>`)

Node type `graft.restore@1.0/LoadRelayVSRModel`, category `loaders/restore`.
