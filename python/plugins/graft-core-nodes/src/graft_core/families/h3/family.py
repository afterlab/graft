"""MiniMax H3 (video with sound): arch `h3`, its family spec and the VAE pair.

The video VAE (24 channels, /16 in space, `17n+5` -> `5n+2` frames) and the audio VAE (32 kHz stereo, 40 latents/s,
64 channels channel-major) register in the VAE registry from here, so `LoadVAE`, `VAEEncode` and `VAEDecode` (and the
audio twins) serve them without naming H3. The text slot (Qwen3-VL-32B read at layer 50, `text.py`) serves LoadTextEncoder and
TextEncodeMiniMaxH3. The transformer is the shared MiniMax DiT (families/minimax_dit) with its audio path; one sampler run
covers both parts of the joint latent (sampling/state.py): the video part on a sigma shift of 12, the audio part on 3, both
over linspace(1, 0, steps + 1) (scheduler "simple"), one pass per step (guidance-distilled), the adapter in `adapter.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import graft as g

from graft_core.components.vae.registry import register_vae
from graft_core.families.h3 import audio_vae, video_vae
from graft_core.families.h3 import config as C
from graft_core.family.fitting import fitting
from graft_core.family.registry import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, register_family

FRAMES_RULE = C.FRAMES_RULE
# Qwen3-VL-32B read at layer 50 (recipe "minimax_h3" in text.py, registered with the H3 nodes; kept out of this module so
# the family registers without importing the text runtime). H3-Image uses the same slot.
TEXT_SLOT = TextSlot(name="qwen", runtime="decoder_llm", subtype="qwen3vl_32b_h3", options={"recipe": "minimax_h3"})
VIDEO = LatentLayout(kind="video", channels=24, spatial=16, temporal=4, frames_rule=FRAMES_RULE, pixel_multiple=32, fps=float(C.FPS))
AUDIO = LatentLayout(kind="audio", channels=64, audio_rate=40.0, sample_rate=audio_vae.SAMPLE_RATE)
LAYOUT = LatentLayout(kind="av", channels=24, spatial=16, temporal=4, frames_rule=FRAMES_RULE, pixel_multiple=32, fps=float(C.FPS), audio_rate=40.0,
                      sample_rate=audio_vae.SAMPLE_RATE, parts={"video": VIDEO, "audio": AUDIO})

RULES = [
    g.model_rule("vae", arch="h3", capabilities=["encoder"], description="MiniMax H3 video VAE (3-D encoder, ViT decoder)",
                 tensors=[{"name": "encoder.down.0.block.0.conv1.weight", "shape": [-1, -1, 3, 3, 3]},
                          {"name": "decoder.x_embedder.weight", "shape": [-1, -1]},
                          {"name": "decoder.proj_out.weight", "shape": [3072, -1]}]),
    g.model_rule("vae", arch="h3", capabilities=["encoder"], description="MiniMax H3 audio VAE (32 kHz stereo)",
                 tensors=[{"name": "pre_block.attn.qkv.weight", "shape": [-1, -1]},
                          {"name": "dec_in_proj.weight", "shape": [-1, -1, 1]},
                          {"name": "decoder.conv_pre.weight", "shape": [-1, -1, 7]}]),
    # The transformer: the 96-wide video and 32-wide audio patch projections, one video head, the refiner.
    g.model_rule("diffusion_model", arch="h3", prefixes=["", "model.diffusion_model.", "diffusion_model."],
                 description="MiniMax H3 transformer (video with sound)",
                 tensors=[{"name": "video_patch_proj.weight", "shape": [-1, 96]}, {"name": "audio_patch_proj.weight", "shape": [-1, 32]},
                          {"name": "final_layer.video_out.weight", "shape": [96, -1]}, {"name": "token_refiner.final_norm.weight"}]),
    # LoRAs in the release's module names (ai-toolkit / ComfyUI, bare, DiffSynth peft, musubi / kohya). H3-Image LoRAs use the
    # same names, so they are indexed as h3 too (Load LoRA reads either onto either transformer).
    *[g.model_rule("lora", arch="h3", prefixes=prefixes, description=f"MiniMax DiT LoRA ({style})", tensors=[{"name": name, "shape": [-1, -1]}])
      for style, name, prefixes in (("ai-toolkit", "blocks.0.attn.qkv_proj.lora_A.weight", ["diffusion_model.", "model.diffusion_model.", ""]),
                                    ("lora_down", "blocks.0.attn.qkv_proj.lora_down.weight", ["diffusion_model.", "model.diffusion_model.", ""]),
                                    ("DiffSynth", "blocks.0.attn.qkv_proj.lora_A.default.weight", ["", "base_model.model."]),
                                    ("musubi", "lora_unet_blocks_0_attn_qkv_proj.lora_down.weight", None))],
    # diffusers / lightx2v names (split q / k / v); the 5376-wide hidden size tells them from other diffusers-named DiT LoRAs
    *[g.model_rule("lora", arch="h3", prefixes=["", "transformer.", "diffusion_model."], description=f"MiniMax DiT LoRA (diffusers names, {s})",
                   tensors=[{"name": f"transformer_blocks.0.attn.to_q.{s}.weight", "shape": [-1, 5376]}]) for s in ("lora_A", "lora_down")],
]


def _sampling(arch: str) -> SamplingDefaults:
    def part(shift: float) -> SamplingDefaults:
        return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": shift}, steps=C.STEPS, cfg=1.0,
                                sampler="euler", scheduler="simple", distilled=True)

    video = part(C.VIDEO_SHIFT)
    return SamplingDefaults(kind="flow", prediction="flow", shift=dict(video.shift), steps=C.STEPS, cfg=1.0, sampler="euler",
                            scheduler="simple", distilled=True, per_part={"video": video, "audio": part(C.AUDIO_SHIFT)})


g.arch_spec("h3", "MiniMax H3", latent={"channels": 24, "downscale": 16, "size_step": 32, "kind": "av", "temporal": 4, "frames_rule": FRAMES_RULE,
                                        "audio_rate": 40.0, "sample_rate": audio_vae.SAMPLE_RATE,
                                        "parts": {"video": {"channels": 24, "downscale": 16, "kind": "video", "temporal": 4,
                                                            "frames_rule": FRAMES_RULE},
                                                  "audio": {"channels": 64, "downscale": 1, "kind": "audio", "audio_rate": 40.0,
                                                            "sample_rate": audio_vae.SAMPLE_RATE}}},
            sampling=fitting(_sampling("h3")))


def _inspect(path: Path) -> Any:
    from graft_core.families.h3.inspect import inspect

    return inspect(path)


def _load(descriptor: dict) -> Any:
    from graft_core.families.h3.loaders import load_transformer

    return load_transformer(descriptor)


def _adapter(module: Any, device: Any, descriptor: dict) -> Any:
    from graft_core.families.h3.adapter import H3Adapter

    return H3Adapter(module, device, descriptor)


def _lora(arch: str, base: Path | None) -> dict[str, Any]:
    from graft_core.families.h3.lora_keys import lora

    return lora(arch, base)


def _activation(shape: tuple[int, ...], rows: int, descriptor: dict) -> int:
    """Peak transient bytes of one call: the packed sequence (video rows of every latent frame, both audio channels and
    about 300 text tokens) through the block's widest buffers (the 28672-wide SwiGLU input, the 21504-wide qkv), bf16."""
    frames, h, w = (int(shape[2]), int(shape[-2]), int(shape[-1])) if len(shape) == 5 else (1, int(shape[-2]), int(shape[-1]))
    audio = C.STEREO * round(frames * C.FRAMES_PER_CHUNK / C.LATENTS_PER_CHUNK / C.FPS * C.AUDIO_LATENTS_PER_SECOND)
    tokens = frames * (h // C.PATCH) * (w // C.PATCH) + 300 + audio
    from graft_core.families.h3.adapter import PIECES_KEY
    from graft_core.families.minimax_dit.network import LONG_ROWS, PIECE_ROWS

    if tokens > LONG_ROWS or descriptor.get(PIECES_KEY):  # the wide layers run in pieces: the states and q, k, v of every row, and one piece of the widest layer
        return rows * (tokens * (21504 + 4 * 5376) + PIECE_ROWS * 3 * 28672) * 2
    return rows * tokens * (28672 + 21504 + 6 * 5376) * 2 * 2


register_vae(video_vae.VAE_ID, detect=video_vae.detect, load=video_vae.LOADER, encode=video_vae.encode, decode=video_vae.decode,
             layout=lambda arch: VIDEO, tile=video_vae.P.TILE, workspace=video_vae.decode_workspace)
register_vae(audio_vae.VAE_ID, detect=audio_vae.detect, load=audio_vae.LOADER, encode=audio_vae.encode, decode=audio_vae.decode,
             layout=lambda arch: AUDIO)

SPEC = FamilySpec(
    arch="h3",
    title="MiniMax H3",
    latent=LAYOUT,
    references=False,
    reference_nodes="Text encode with keyframes (MiniMax H3 FL2VA) or Text encode with references (MiniMax H3 Ref2VA)",
    token_extras={"token_tags": 1},  # a token without a tag is text
    sampling=_sampling,
    adapter=_adapter,
    rules=RULES,
    inspect=_inspect,
    load_network=_load,
    text=(TEXT_SLOT,),
    vae=video_vae.VAE_ID,
    lora=_lora,
    lora_component="transformer",
    patch_points=("minimax_dit.pre_blocks",),
    activation=_activation,
)

register_family(SPEC)
