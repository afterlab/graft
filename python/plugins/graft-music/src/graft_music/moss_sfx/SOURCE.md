# MOSS-SoundEffect v2.0 sources

- `dit.py`: the audio DiT of OpenMOSS/MOSS-TTS `moss_soundeffect_v2` (Apache-2.0, `LICENSE-moss-soundeffect` at the pack root; commit
  6d24d68d3cb785c9ce8b627e18e1ae83c162c7f0): `WanAudioModel`, `DiTBlock` and `model_fn_wan_video` of `diffsynth/models/wan_audio_dit.py`,
  `wan_video_dit.py` and `pipelines/wan_audio.py`, re-expressed on plain torch with the checkpoint's own (diffusers) tensor names, so a file
  loads without renaming. Attention goes through Graft's shared `attention()`; flash-attn, SageAttention and torch.compile with CUDA graphs are
  not used (speed only). Checked on tiny random weights against the release's own classes (`tests/moss_sfx_reference.py`).
- `dac.py`: the decoding half of the DAC of `diffsynth/models/dac_vae.py` (continuous variant: `post_quant_conv`, `decoder.model.*`), with
  weight normalisation folded at load. The release's file is a pickle (`vae_128d_48k.pth`); it is read weights-only through the shared policy
  and one that holds more than tensors and plain numbers is refused. The encoder and the quantiser are not built.
- `text.py`: the prompt handling of `pipeline_moss_soundeffect.py` and `WanPrompter` (the ` duration: X.Xs` suffix, whitespace clean-up,
  512 tokens right-padded with the padding rows zeroed) on Qwen3-1.7B through the shared text runtime; the runtime's weight-markup stripping
  is bypassed, as the release reads the text as written. The release's `Qwen3TextEncoder` takes `hidden_states[-1]`, the final norm's output.
- `family.py`: Graft's own. The schedule is `FlowMatchScheduler(sigma_min=0, extra_one_step=True)` with shift 5, which the shared Sampler's
  `simple` scheduler reproduces at 100 steps (tested); classifier-free guidance is the release's `neg + s (pos - neg)`.
- Not ported: training and fine-tuning, the Gradio demo, batch prompts of the release's CLI, the other DiT sizes' presets of the release (a
  file of another width loads by its shapes, none is published), the v1 `MossTTSDelay` backbone.
- Weights: OpenMOSS-Team/MOSS-SoundEffect-v2.0, Apache-2.0, not gated. The text encoder file is the release's first shard (it holds every tensor
  of Qwen3-1.7B except `lm_head`, which is tied to the embedding and never used here).
