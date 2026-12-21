# Load MiniMax Music 3

Load the MiniMax Music 3 text encoder (global + local language models and the tokenizer), its DiT (flow transformer + condition encoder) and its Flow-VAE decoder. bf16, fp16, fp32 and int8 files load as they are.

## Inputs

- **Text encoder** (`ModelFile<text_encoder>`): The MiniMax Music 3 text encoder file (full or pruned; bf16 or int8).
- **DiT** (`ModelFile<diffusion_model>`): The MiniMax Music 3 DiT file (fp32, fp16 or int8).
- **VAE** (`ModelFile<vae>`): The MiniMax Music 3 Flow-VAE decoder file (dav).
- **dtype** (`String`, default auto, advanced): Compute precision of the language models and the DiT; auto: bf16 on a GPU, fp32 on the CPU. The VAE runs in fp32.
- **Residency** (`String`, default auto, advanced): auto: the model manager decides. keep_loaded: stays loaded across runs (Free VRAM skips it). unload_after_use: unloaded once the last node of the run that uses it has finished.

## Outputs

- **Text encoder** (`Clip<minimax_music3>`)
- **DiT** (`Model<minimax_music3>`)
- **VAE** (`Vae<minimax_music3>`)

Node type `graft.music@1.0/LoadMiniMaxMusic3`, category `music/minimax-music3`.
