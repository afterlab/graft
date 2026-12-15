# YuE2: sources and licences

The YuE2 network (`network.py`), the prompt protocol (`protocol.py`), the tokenizer (`tokenizer.py`), the two
autoregressive stages (`sampling.py`), the acoustic flow-matching stage (`nar.py`) and the VAE (`vae.py`) are ports of
multimodal-art-projection/YuE at commit `1116bea76032bee5668e5f097294d082fa0b84f0` (package `yue2-infer` 0.1.6):

- `src/yue2/modeling_yue2.py`, `src/yue2/nar.py`, `src/yue2/sampling.py`, `src/yue2/protocol.py`,
  `src/yue2/tokenization_yue2.py`, `src/yue2/modeling_vae.py`; `yue2_generation_config.json` of the model repository
  for the sampling defaults ("yue2-native-v1").

YuE2 code: Copyright the YuE2 authors (Multimodal Art Projection), licensed under the Apache License, Version 2.0
(http://www.apache.org/licenses/LICENSE-2.0).

The VAE's Oobleck encoder / decoder and SnakeBeta activation come, through `modeling_vae.py`, from stable-audio-tools
(commit `a6ae0cdf8b2eb1567a4b42ceadddec3712d99d45`) and BigVGAN, under the MIT licences below.

The example graph's style tags, lyrics ("City Lights") and ABC score are the YuE repository's original examples
(`examples/song.json`, `examples/score.abc`, Apache-2.0).

Not used: SheetSage2 and MERT-v2 (no code licence stated; not part of this port), the Hugging Face model repository's
custom code, vLLM, the CUDA-graph and fp8 paths. The model weights are licensed separately by their authors (shown
with any declared download); Graft does not ship them.

Changes from upstream: transformers' model classes and generation loop are not used (a plain module with the
checkpoint's names, an append-only key/value cache); attention runs through Graft's shared call site with the key /
value heads repeated for grouped-query attention; the tokenizer's byte-pair merge is written out (no tiktoken
package); weight normalisation is computed in the convolution modules (legacy `weight_g` / `weight_v` names kept);
the VAE decodes in exact halo tiles of 1024 frames.

No watermark: the upstream pipeline applies none, so Graft adds none.

## stable-audio-tools

```
MIT License

Copyright (c) 2023 Stability AI

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## BigVGAN (SnakeBeta)

```
MIT License

Copyright (c) 2022 NVIDIA CORPORATION.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
