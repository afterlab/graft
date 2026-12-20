# Load ACE Flash audio decoder

Load the ACE Music V1 Flash audio decoder (decoder/weights.safetensors): latents to 48 kHz stereo through a predicted spectrum and an inverse STFT.

## Inputs

- **Decoder** (`ModelFile<vae>`)
- **dtype** (`String`, default auto, advanced): auto: fp16, as upstream on a GPU (about 54 dB from fp32); the inverse STFT always runs in fp32.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Decoder** (`Vae<A>`)

Node type `graft.music@1.1/LoadAceFlashDecoder`, category `music/ace-flash`.
