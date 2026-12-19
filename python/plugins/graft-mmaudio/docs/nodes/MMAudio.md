# MMAudio (sound for video)

Make a soundtrack for a video clip that follows what happens on screen, guided by a text prompt. The clip is read at 8 frames per second by CLIP (what is shown) and at 25 by a Synchformer (when things happen); the model writes up to 8 seconds of mono audio (16 kHz or 44.1 kHz, as the chosen model is). The video output is the input clip with the new audio under it, replacing any audio it had; the audio output is the sound alone. The model file needs its four companion files in the same folder (audio VAE, vocoder, Synchformer, DFN5B CLIP). Runs offline; every file is read without running pickled code.

## Inputs

- **video** (`Video`)
- **model** (`ModelFile<mmaudio>`)
- **prompt** (`String`, default ""): What the sound should be, e.g. "footsteps on gravel". May be empty.
- **negative_prompt** (`String`, default "", advanced): What the sound should not be; empty uses the model's own empty text.
- **duration** (`Float`, default 0.0, advanced): Seconds of the clip to sound, from its start; 0 uses the clip's length up to 8 s (what the models were trained on).
- **steps** (`Int`, default 25): Euler steps.
- **cfg** (`Float`, default 4.5): Guidance strength.
- **seed** (`Seed`, default {"mode": "fixed", "value": 0})
- **precision** (`String`, default auto, advanced): auto: bf16 on a GPU, fp32 on the CPU. The audio decoders always run in fp32.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **video** (`Video`)
- **audio** (`Audio`)

Node type `graft.mmaudio@1.0/MMAudio`, category `audio/video`.
