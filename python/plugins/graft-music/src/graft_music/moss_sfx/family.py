"""MOSS-SoundEffect v2.0: arch `moss_sfx` (128-channel DAC latents, 48 kHz mono), its header rule, the DAC decoder in the core VAE
registry (decode only) and the family spec. The shared Sampler runs the DiT (flow matching, shift 5, CFG with a negative prompt);
the Qwen3-1.7B text slot reads prompts through the recipe of `text.py`.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

from graft_core.toolkit.family import FamilySpec, LatentLayout, SamplingDefaults, TextSlot, fitting, register_family, register_vae
from graft_core.toolkit.sampling import expand_batch
from graft_music.moss_sfx import dit, text

ARCH = "moss_sfx"
VAE_ID = "moss_dac48k"
SAMPLE_RATE = 48000
HOP = 960  # samples per latent frame (the DAC's decoder rates 8 x 5 x 4 x 3 x 2): 50 latent frames per second
RATE = SAMPLE_RATE / HOP
CHANNELS = 128
MAX_SECONDS = 30.0
SHIFT, STEPS, CFG = 5.0, 100, 4.0
LAYOUT = LatentLayout(kind="audio", channels=CHANNELS, audio_rate=RATE, sample_rate=SAMPLE_RATE)


def _sampling(arch: str) -> SamplingDefaults:
    return SamplingDefaults(kind="flow", prediction="flow", shift={"mode": "shift", "shift": SHIFT}, steps=STEPS, cfg=CFG, sampler="euler",
                            scheduler="simple", cfg_mode="standard")


g.arch_spec(ARCH, "MOSS-SoundEffect", latent={"channels": CHANNELS, "downscale": 1, "kind": "audio", "audio_rate": RATE, "sample_rate": SAMPLE_RATE},
            sampling=fitting(_sampling(ARCH)))
g.category_label("music/moss-sfx", "MOSS-SoundEffect")

RULES = [
    g.model_rule("diffusion_model", arch=ARCH, prefixes=["", "transformer.", "model.diffusion_model."], description="MOSS-SoundEffect v2.0 audio DiT",
                 tensors=[{"name": "patch_embedding.weight", "shape": [-1, CHANNELS, 1]}, {"name": "condition_embedder.time_proj.weight"},
                          {"name": "blocks.0.attn2.to_q.weight"}, {"name": "scale_shift_table", "shape": [1, 2, -1]}]),
]


class Adapter:
    """One call of the DiT for the shared Sampler: latents `[entries * B, 128, T]`, the flow time as the timestep (x 1000), the
    prompt rows `[1, 512, 2048]` of each entry."""

    reads = ()

    def __init__(self, module: torch.nn.Module, device: torch.device, descriptor: dict[str, Any]):
        self.net, self.device = module, device

    def __call__(self, x_in: torch.Tensor, t: Any, entries: list[Any], extra: dict[str, Any] | None = None) -> torch.Tensor:
        n = x_in.shape[0]
        b = n // len(entries)
        context = torch.cat([expand_batch(e.cross_attn, b) for e in entries]).to(self.device)
        width = self.net.cfg["text_dim"]
        if context.shape[-1] != width:
            raise g.UserError(f"the prompt is {context.shape[-1]} wide and this DiT reads {width}: encode it with the Qwen3-1.7B text encoder of MOSS-SoundEffect")
        t = torch.as_tensor(t, device=self.device).float().reshape(-1)
        timestep = (t.expand(n) if t.numel() == 1 else t) * 1000.0
        return self.net(x_in.to(self.device, torch.float32), timestep, context).float()


def _adapter(module: Any, device: Any, descriptor: dict) -> Adapter:
    return Adapter(module, device, descriptor)


def _load(descriptor: dict) -> Any:
    from graft_music.moss_sfx.loaders import load_dit

    return load_dit(descriptor)


def decode(module: Any, samples: torch.Tensor, *, check: Any = None, **_: Any) -> torch.Tensor:
    """Latents `[B, 128, T]` -> mono waveform `[B, 1, T * 960]` at 48 kHz, in float32 (the release decodes in float32)."""
    dev = g.module_device(module)
    with torch.inference_mode():
        out = module.decode(samples.to(dev, torch.float32))
    if check is not None:
        check()
    return out.float()


def empty_latent(seconds: float, batch: int = 1) -> tuple[g.LatentValue, float]:
    """The zero latent of 30 s (the model always denoises that much) and the asked length, rounded to 0.1 s."""
    seconds = round(float(seconds), 1)
    if not 0.0 < seconds <= MAX_SECONDS:
        raise g.UserError(f"MOSS-SoundEffect makes 0.1 to {MAX_SECONDS:g} seconds of sound, got {seconds:g}")
    frames = round(MAX_SECONDS * RATE)
    return g.LatentValue(samples=torch.zeros(int(batch), CHANNELS, frames), arch=ARCH, sample_rate=SAMPLE_RATE), seconds


def encode(module: Any, waveform: torch.Tensor, **_: Any) -> torch.Tensor:
    raise g.Unsupported("MOSS-SoundEffect makes sound from text: its DAC decoder has no encoder here")


register_vae(VAE_ID, detect=lambda shapes: None, load="graft_music.moss_sfx_vae", encode=encode, decode=decode, layout=lambda arch: LAYOUT)

SPEC = FamilySpec(
    arch=ARCH,
    title="MOSS-SoundEffect",
    latent=LAYOUT,
    sampling=_sampling,
    adapter=_adapter,
    rules=RULES,
    load_network=_load,
    text=(TextSlot(name=text.SLOT, runtime="decoder_llm", subtype=text.SUBTYPE, options={"recipe": text.RECIPE.id}),),
    vae=VAE_ID,
    references=False,
)

register_family(SPEC)
