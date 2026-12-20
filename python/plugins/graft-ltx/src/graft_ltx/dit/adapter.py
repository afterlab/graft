"""The LTX-2.5 network call (`FamilySpec.adapter`): one forward of the audio-video transformer on a batch of conditioning entries.

The sampler (`graft_core.sampling.joint`) hands a joint latent as PartStates: video `[N, 128, F, h, w]` (one token per
latent cell, frame-major) and audio `[N, 128, L]` (one token per latent frame; the 128 values are channel * 16 + mel bin, as
diffusers packs `[B, 8, L, 16]`). Model time t (flow: sigma) is scaled by 1000 for the timestep embedders; `sigma` (prompt
AdaLN) and the cross-modal timesteps follow diffusers' `use_cross_timestep=True` (LTX-2.3 and later). RoPE positions are
pixel-space patch bounds with the causal first-frame offset, time divided by the clip's frame rate (the entries'
`frame_rate` extra, 24 by default).

Text: each entry's projected features (`text.project`) run through the DiT file's two connectors once per sampler run (the
registers replace the left padding), so the context is `[1, 1024, 4096]` / `[1, 1024, 2048]` with no mask.

Conditions (`extras["ltx_guides"]`, node LTX condition frames), as diffusers' `LTX2ConditionPipeline` and `LTX2ICLoraPipeline`:

- `frame` guides at pixel frame 0 replace the first latent frames' tokens: the network sees the clean latent there with
  model time t * (1 - strength), and the prediction returned for those tokens is the velocity towards
  `x0 * (1 - strength) + clean * strength`, so the sampled latent ends on the condition (strength 1);
- `frame` guides at a later frame are appended as keyframe tokens at that frame's time (a single picture spans one
  pixel frame), at model time t * (1 - strength); their predictions are dropped;
- `reference` guides (IC-LoRA control videos) are appended at model time 0 with the target's positions (spatial positions
  times the reference downscale factor).

Guidance passes (`guidance.LtxGuidance`): `extra["stg_blocks"]` perturbs those blocks' self-attention (values only),
`extra["isolate_modalities"]` turns the audio-to-video and video-to-audio attention off.
"""

from __future__ import annotations

from typing import Any

import graft as g
import torch

DEFAULT_FPS = 24.0
GUIDES = "ltx_guides"
AUDIO = "ltx_audio"
GUIDE_NOISE_SEED = 1000  # of the first guide below full strength; the next ones count on
TIME_SCALE = 1000.0


def pack_video(x: torch.Tensor) -> torch.Tensor:
    """`[N, C, F, h, w]` -> `[N, F * h * w, C]`."""
    n, c = x.shape[:2]
    return x.reshape(n, c, -1).transpose(1, 2)


def unpack_video(tokens: torch.Tensor, f: int, h: int, w: int) -> torch.Tensor:
    n, _, c = tokens.shape
    return tokens.transpose(1, 2).reshape(n, c, f, h, w)


def keyframe_coords(f: int, h: int, w: int, pixel_frame: int, pixels: int, fps: float, device: torch.device) -> torch.Tensor:
    """diffusers `_prepare_keyframe_coords`: positions of appended keyframe tokens `[1, 3, f * h * w, 2]` (no causal fix, time offset by
    the pixel frame, a single picture spans one pixel frame, time in seconds)."""
    dev = device
    grid = torch.stack(torch.meshgrid(torch.arange(f, dtype=torch.float32, device=dev), torch.arange(h, dtype=torch.float32, device=dev),
                                      torch.arange(w, dtype=torch.float32, device=dev), indexing="ij"), dim=0)
    ends = grid + torch.ones(3, 1, 1, 1, device=dev)
    coords = torch.stack([grid, ends], dim=-1).flatten(1, 3).unsqueeze(0)
    coords = coords * torch.tensor((8.0, 32.0, 32.0), device=dev).view(1, 3, 1, 1)
    coords[:, 0] = coords[:, 0] + pixel_frame
    if pixels == 1:
        coords[:, 0, :, 1:] = coords[:, 0, :, :1] + 1
    coords[:, 0] = coords[:, 0] / fps
    return coords


def _scalar_t(t: Any, n: int, device: torch.device) -> torch.Tensor:
    t = torch.as_tensor(t, dtype=torch.float32, device=device)
    return t.reshape(1).expand(n) if t.numel() == 1 else t.reshape(n, -1)[:, 0]


class LtxAdapter:
    """`(x_in, t, entries, extra) -> {"video": v, "audio": a}` velocities in float32 (module docstring)."""

    batch_tokens = "pad"
    reads = (GUIDES, "stg_blocks", "isolate_modalities")

    def __init__(self, network: torch.nn.Module, device: torch.device, *, dtype: torch.dtype = torch.bfloat16,
                 descriptor: dict | None = None):
        from graft_ltx.lora import reference_scale

        self.network, self.device, self.dtype = network, device, dtype
        self.reference_scale = reference_scale(descriptor)
        self.text_width = int(network.config.cross_attention_dim)
        self._context: dict[int, tuple[torch.Tensor, torch.Tensor, Any]] = {}
        self._noise: dict[int, torch.Tensor] = {}

    # -- text -------------------------------------------------------------------------------------------------------
    def context(self, entry: Any) -> tuple[torch.Tensor, torch.Tensor]:
        key = id(entry)
        hit = self._context.get(key)
        if hit is not None and hit[2] is entry:
            return hit[0], hit[1]
        extras = entry.extras or {}
        video = entry.cross_attn
        audio = extras.get(AUDIO)
        if audio is None or video.shape[-1] != self.text_width:
            raise g.UserError(f"this LTX model takes text conditioning {self.text_width} wide with audio features: encode the prompt with "
                              "Text encode LTX and the LTX-2.5 Gemma text encoder")
        mask = extras.get("attention_mask")
        mask = torch.ones(video.shape[:2], dtype=torch.bool) if mask is None else torch.as_tensor(mask).reshape(video.shape[:2]).bool()
        dev, dt = self.device, self.dtype
        add = ((mask.to(dev).long() - 1).to(dt) * torch.finfo(dt).max).reshape(mask.shape[0], 1, 1, -1)
        net = self.network
        v, vmask = net.video_connector(video.to(dev, dt), add)
        v = v * (vmask < 1e-6).to(v.dtype).reshape(v.shape[0], v.shape[1], 1)  # as diffusers' LTX2TextConnectors (all ones with registers)
        a, _ = net.audio_connector(audio.to(dev, dt), add)
        self._context[key] = (v, a, entry)
        return v, a

    # -- conditions -------------------------------------------------------------------------------------------------
    def _keyframe_coords(self, f: int, h: int, w: int, pixel_frame: int, pixels: int, fps: float) -> torch.Tensor:
        return keyframe_coords(f, h, w, pixel_frame, pixels, fps, self.device)

    def _guide_noise(self, index: int, like: torch.Tensor) -> torch.Tensor:
        """The noise of guide `index` for the batch rows `like`: the same on every step, in every run and for every prompt of a call."""
        n = self._noise.get(index)
        if n is None or n.shape != like.shape:
            gen = torch.Generator(device="cpu").manual_seed(GUIDE_NOISE_SEED + index)
            n = self._noise[index] = torch.randn(like.shape, generator=gen, dtype=torch.float32).to(like.device)
        return n

    # -- call -------------------------------------------------------------------------------------------------------
    def __call__(self, x_in: Any, t: Any, entries: list[Any], extra: dict | None = None) -> dict[str, torch.Tensor]:
        extra = dict(extra or {})
        dev, dt = self.device, self.dtype
        xv, xa = x_in["video"].to(dev, torch.float32), x_in["audio"].to(dev, torch.float32)
        nb, _, f, h, w = xv.shape
        b = nb // len(entries)
        tv = _scalar_t(t["video"], nb, dev)
        ta = _scalar_t(t["audio"], nb, dev)
        extras0 = entries[0].extras or {}
        fps = float(extras0.get("frame_rate") or DEFAULT_FPS)
        net = self.network

        tokens = pack_video(xv)
        clean = torch.zeros_like(tokens)
        cmask = torch.zeros(tokens.shape[:2], device=dev)
        coords = net.rope.prepare_video_coords(nb, f, h, w, dev, fps=fps)
        extra_tokens, extra_coords, extra_t = [], [], []
        per_frame = h * w
        for gi, guide in enumerate(extras0.get(GUIDES) or []):
            lat = guide["latent"].to(dev, torch.float32)
            strength = float(guide.get("strength", 1.0))
            kind = guide.get("kind", "frame")
            gf, gh, gw = lat.shape[2:]
            packed = pack_video(lat).expand(nb, -1, -1)
            if kind == "frame" and int(guide.get("frame", 0)) == 0:
                if (gh, gw) != (h, w):
                    raise g.UserError(f"a frame condition of {gw * 32}x{gh * 32} pixels does not match the {w * 32}x{h * 32} video")
                n = min(gf, f) * per_frame
                clean[:, :n] = packed[:, :n]
                cmask[:, :n] = torch.maximum(cmask[:, :n], torch.full_like(cmask[:, :n], strength))
                continue
            if kind == "reference":
                scale = int(guide.get("scale") or 1)
                want = self.reference_scale
                if want is not None and scale != want:
                    raise g.UserError(f"this IC-LoRA takes its control video at 1/{want} of the clip's size and the guide is at 1/{scale}: wire "
                                      f"the model with the LoRA into LTX frame guides, or set Downscale there to {want}")
                c = net.rope.prepare_video_coords(nb, gf, gh, gw, dev, fps=fps)
                if scale != 1:
                    c[:, 1:] = c[:, 1:] * scale
                if int(guide.get("frame", 0)) > 0:
                    c[:, 0] = c[:, 0] + int(guide["frame"]) / fps
                extra_coords.append(c)
                extra_tokens.append(packed)
                extra_t.append(torch.zeros(nb, packed.shape[1], device=dev))
                continue
            c = self._keyframe_coords(gf, gh, gw, int(guide["frame"]), int(guide.get("pixels", 1)), fps).expand(nb, -1, -1, -1)
            level = (tv * (1.0 - strength)).view(nb, 1, 1)
            if strength < 1.0:
                packed = packed * (1.0 - level) + self._guide_noise(gi, packed[:b]).repeat(len(entries), 1, 1) * level
            extra_coords.append(c)
            extra_tokens.append(packed)
            extra_t.append((tv * (1.0 - strength)).view(nb, 1).expand(nb, packed.shape[1]))
        m = cmask.unsqueeze(-1)
        model_in = tokens * (1.0 - m) + clean * m
        tok_t = tv.view(nb, 1) * (1.0 - cmask)
        if extra_tokens:
            model_in = torch.cat([model_in, *extra_tokens], dim=1)
            tok_t = torch.cat([tok_t, *extra_t], dim=1)
            coords = torch.cat([coords, *extra_coords], dim=2)

        audio_tokens = xa.transpose(1, 2)
        audio_coords = net.audio_rope.prepare_audio_coords(nb, audio_tokens.shape[1], dev)
        ctx_v, ctx_a = [], []
        for e in entries:
            v, a = self.context(e)
            ctx_v.append(v.expand(b, -1, -1))
            ctx_a.append(a.expand(b, -1, -1))
        out_v, out_a = net(
            hidden_states=model_in.to(dt),
            audio_hidden_states=audio_tokens.to(dt),
            encoder_hidden_states=torch.cat(ctx_v),
            audio_encoder_hidden_states=torch.cat(ctx_a),
            timestep=tok_t * TIME_SCALE,
            audio_timestep=ta * TIME_SCALE,
            sigma=tv * TIME_SCALE,
            audio_sigma=ta * TIME_SCALE,
            num_frames=f, height=h, width=w, fps=fps, audio_num_frames=audio_tokens.shape[1],
            video_coords=coords,
            audio_coords=audio_coords,
            isolate_modalities=bool(extra.get("isolate_modalities", False)),
            spatio_temporal_guidance_blocks=list(extra.get("stg_blocks") or []) or None,
            use_cross_timestep=True,
            return_dict=False,
        )
        vel = out_v[:, : tokens.shape[1]].float()
        if bool((cmask > 0).any()):
            sigma = tv.view(nb, 1, 1)
            x0 = model_in[:, : tokens.shape[1]] - sigma * vel
            x0 = x0 * (1.0 - m) + clean * m
            safe = torch.where(sigma > 0, sigma, torch.ones_like(sigma))
            vel = torch.where(sigma > 0, (tokens - x0) / safe, vel)
        return {"video": unpack_video(vel, f, h, w), "audio": out_a.float().transpose(1, 2).contiguous()}
