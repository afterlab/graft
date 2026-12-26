# Sources of the Qwen-Image family

| Files | From | Licence |
| --- | --- | --- |
| `network.py`, `adapter.py`, `layered.py` | the transformer and the Qwen-Image, Edit Plus and Layered pipelines of diffusers (imported, or written after them; each file names what it follows) | Apache-2.0 |
| `marigold.py` | [huawei-bayerlab/marigold-v2](https://github.com/huawei-bayerlab/marigold-v2) at `9926d93b0780de5f64bee20895b25a56a98ffbf8`: the one-step call of `marigoldv2/experiments/20260316_qwen_depth/network_graph.py` (`QwenImageEdit2509Step`) and the output adapters of `marigoldv2/validation/folder_steps.py` | Apache-2.0 |

Changed against Marigold v2: the picture is encoded to the mean of the VAE's distribution, not to a random draw from it, so the same
picture gives the same maps; the step runs through Graft's network call and memory manager; the base colour is written with the sRGB curve
(Marigold v2 uses a plain 2.2 gamma). `tests/test_tatami.py` holds the step and the adapters beside the release's own code
(`tests/tatami_reference.py`) on tiny random weights.

Which LoRA goes with which prompt and VAE, and what is made of the decoded pictures, follows the model card and the published workflows of
[Comfy-Org/Comfy-Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami) (Apache-2.0). No code of ComfyUI (GPL-3.0) is used: the seamless
tiling (`graft_core/seamless`) is Graft's own design.
