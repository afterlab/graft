# Separate stems (RoFormer)

Split a track into one stem and the rest with a BS-RoFormer or Mel-Band RoFormer checkpoint (architecture read from the file; a vocals model gives vocals and the instrumental). Works at 44.1 kHz in overlapping chunks; the outputs are 44.1 kHz stereo (a mono checkpoint runs on each channel by itself). Settings the file cannot tell (STFT hop, chunk length) come from the architecture's defaults or a YAML with the same name next to the weights. Runs offline.

## Inputs

- **audio** (`Audio`)
- **model** (`ModelFile<stems>`)
- **chunk_size** (`Int`, default 0, advanced): Samples per chunk at 44.1 kHz; 0 uses the checkpoint's default (352,800 for Mel-Band RoFormer).
- **overlap** (`Int`, default 0, advanced): Chunks overlapping each sample; 0 uses the default (2).
- **dtype** (`String`, default auto, advanced): auto is fp32, which matches the reference; fp16 and bf16 are faster and use less memory.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **stem** (`Audio`)
- **remainder** (`Audio`)

Node type `graft.stems@1.1/SeparateStems`, category `audio/stems`.
