# TaoMate-RefVSR: what is Graft's and what is adapted

TaoMate-RefVSR (TaoLiveAIGC, Taobao & Tmall Group) is reference-guided two-step video super-resolution on MiniMax H3 Ref2VA.
Its weights are on Hugging Face (TaoLiveAIGC/TaoMate-RefVSR @ af5609462769ef88096229319e75963ed65e4c79, the "1550-raw" release).
Its code repository (TaoLiveAIGC/TaoMate-RefVSR on GitHub @ d768526412b22ff9b49489fc27a81f3d812852d0) has no licence file: its
notices give Apache-2.0 to "the original release code" but leave the runtime's unmarked files without a licence. So Graft's
code is its own, and nothing of that repository is copied.

| File | Origin |
|---|---|
| `pipeline.py` | Graft's own, written from the model card, the GitHub README, the project page (examples/tea-1550, examples/zerogpu) and the weight shapes: 24 fps, edge padding to the H3 grid, encode, latent upsample, noise to sigma 0.5, Euler over linspace(sigma, 0, steps + 1), references in prompt order, the HD opening frame as a read-only prefix at the clip's first frame, the clip's sound kept; the transformer call is Graft's Ref2VA packing with a held frame and clean sound, in the core pack (`graft_core.families.h3.held`, reached through `graft_core.packs.h3`). Windows, their cross-fades and decoding in parts are Graft's (the release denoises the whole clip). |
| `upsampler.py` | Adapted from LBH-123-AI/Comfyui_Minimax_h3_latent_Upscaler @ f34cadb19f10fee7e36091b690cac39b4eb40573, `nodes/minimax_h3_latent_upscaler_3d.py` (MIT, its licence in LICENSE-taomate.md): the residual and temporal blocks, the scale embedding and the temporal chunking. Graft's additions, as TaoMate's notices name them: the spatial residual block (its place from the weight names) and the latent normalisation, read from the weights (the module docstring says how). |
| `lora_keys.py`, `loaders.py`, `nodes.py` | Graft's own. The adapter's names are the MiniMax DiT's own (`graft_core.families.minimax_dit`); its `lora_a` / `lora_b` factors are read by Graft's LoRA engine (`graft_core.loras.keys`), the fused `qkv_proj` rows as [q; k; v]. |

Licences: the code here is Apache-2.0 (Graft's), `upsampler.py` also carries LBH-123-AI's MIT notice. The weights are under
the MiniMax H3 Community License (territorial and use limits) and the release's usage notice: for academic research and
demonstration, no commercial use (LICENSE-taomate.md).
