"""CT6 differential: this plugin's FLUX IP-Adapter pieces against diffusers' implementation of the same release.

diffusers (a dependency of the plugin) carries the reference projection (`ImageProjection`, which its converter builds
for the XLabs files: `proj` -> `image_embeds`, 16 tokens for the v2 release) and the reference attention processor
(`FluxIPAdapterAttnProcessor`, whose third output `FluxTransformerBlock` adds after the feed-forward). Compared with the
same weights and inputs:

1. the projection on random image embeds, fp32;
2. one whole double block (diffusers' `FluxTransformerBlock`, random weights, fp32) with the release's layer 0: our
   `FluxIpProcessor` around the block's own processor against the reference processor (both stream outputs);
3. the real transformer (the gate's base, bf16 compute) on a 512x512 latent with every double block's layer: ours
   against the reference processors at weight 1 (linear) and with per-block weights (ease_in, the reference scale per
   processor), the adapter's own effect printed next to the difference; a left-half mask on one block's image attention,
   then one whole call with the mask on the injection only and with the regional composite; after restoring, the
   output equals the plain one;
4. the vision side: our loader + preparation against transformers' `from_pretrained` model + `CLIPImageProcessor`.

Dev tooling; no node imports it. The transformer's processors are restored before it returns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from graft_control.ipadapter import attention
from graft_control.ipadapter.flux_attention import FluxIpProcessor, double_names
from graft_control.ipadapter.flux_regional import RegionalComposite
from graft_control.ipadapter.weights import flux_blocks, layer_weights
from graft_control.loaders.ipadapter import FLUX_K, FLUX_V, ipadapter_descriptors, load_ip_layers, load_ip_projection


def _stats(a: torch.Tensor, b: torch.Tensor) -> tuple[float, float]:
    d = (a.float() - b.float()).abs()
    return float(d.max()), float(d.mean())


def _diff(a: torch.Tensor, b: torch.Tensor) -> str:
    mx, mean = _stats(a, b)
    return f"max abs diff {mx:.3e}, mean {mean:.3e} (reference max |x| {float(b.float().abs().max()):.3e})"


def _part(layers: Any, tokens: torch.Tensor, scales: list[float], mask: torch.Tensor | None = None) -> attention.Part:
    rows = torch.arange(tokens.shape[0], device=tokens.device)
    s = torch.tensor(scales, device=tokens.device).view(-1, 1).expand(-1, tokens.shape[0]).contiguous()
    return attention.Part(layers, rows, tokens, s, [x != 0 for x in scales], [mask], tokens.shape[0])


def _left_mask(size: int) -> torch.Tensor:
    m = torch.zeros(1, size, size)
    m[:, :, : size // 2] = 1.0
    return m


def _halves(t: torch.Tensor, grid: int) -> tuple[float, float]:
    """Mean |t| over the left and right halves of a packed `[1, grid * grid, C]` token tensor."""
    g = t.float().abs().mean(-1).view(grid, grid)
    return float(g[:, : grid // 2].mean()), float(g[:, grid // 2:].mean())


def _reference_processor(state: dict[str, torch.Tensor], n: int, scale: float, device: torch.device, dtype: torch.dtype):
    from diffusers.models.transformers.transformer_flux import FluxIPAdapterAttnProcessor

    p = FluxIPAdapterAttnProcessor(hidden_size=3072, cross_attention_dim=4096, num_tokens=(16,), scale=scale, device=device, dtype=dtype)
    k, v = f"double_blocks.{n}.processor.{FLUX_K}", f"double_blocks.{n}.processor.{FLUX_V}"
    p.load_state_dict({"to_k_ip.0.weight": state[f"{k}.weight"], "to_k_ip.0.bias": state[f"{k}.bias"],
                       "to_v_ip.0.weight": state[f"{v}.weight"], "to_v_ip.0.bias": state[f"{v}.bias"]})
    return p.eval()


def _projection(state: dict[str, torch.Tensor], proj_d: dict, device: torch.device) -> list[str]:
    from diffusers.models.embeddings import ImageProjection

    theirs = ImageProjection(image_embed_dim=768, cross_attention_dim=4096, num_image_text_embeds=16)
    theirs.load_state_dict({k[len("ip_adapter_proj_model."):].replace("proj", "image_embeds"): v.float() for k, v in state.items()
                            if k.startswith("ip_adapter_proj_model.")})
    ours = load_ip_projection({**proj_d, "dtype": "fp32"})
    x = torch.randn(2, 768, generator=torch.Generator().manual_seed(1))
    with torch.inference_mode():
        return [f"projection (16 tokens x 4096), fp32: {_diff(ours.to(device)(x.to(device)), theirs.to(device)(x.to(device)))}"]


def _block(state: dict[str, torch.Tensor], layers: Any, tokens: torch.Tensor, device: torch.device) -> list[str]:
    from diffusers.models.transformers.transformer_flux import FluxTransformerBlock

    torch.manual_seed(0)
    block = FluxTransformerBlock(dim=3072, num_attention_heads=24, attention_head_dim=128).to(device).eval()
    g = torch.Generator(device="cpu").manual_seed(2)
    img, txt, temb = (torch.randn(*s, generator=g).to(device) for s in ((1, 256, 3072), (1, 64, 3072), (1, 3072)))
    from diffusers.models.transformers.transformer_flux import FluxPosEmbed

    from graft_core.toolkit.sampling import flux_image_ids as image_ids

    ids = torch.cat([torch.zeros(64, 3), image_ids(32, 32)]).to(device)  # 64 text + 16x16 image tokens, the real rotary table
    rope = FluxPosEmbed(theta=10000, axes_dim=[16, 56, 56])(ids)
    lines = []
    with torch.inference_mode():
        plain = block(img, txt, temb, rope)
        run = attention.IpRun({"ip": layers}, None, device, ["0"], blocks=flux_blocks(1))
        run.latent = (32, 32)
        run.parts = [_part(layers, tokens, [0.8])]
        original = block.attn.processor
        block.attn.set_processor(FluxIpProcessor(original, run, 0))
        ours = block(img, txt, temb, rope)
        block.attn.set_processor(_reference_processor(state, 0, 0.8, device, torch.float32))
        theirs = block(img, txt, temb, rope, joint_attention_kwargs={"ip_hidden_states": [tokens]})
        block.attn.set_processor(original)
    lines.append(f"one double block (random weights, release layer 0, weight 0.8), fp32: image stream {_diff(ours[1], theirs[1])}; "
                 f"text stream {_diff(ours[0], theirs[0])}; adapter effect max {_stats(ours[1], plain[1])[0]:.3e}")
    return lines


def _transformer(net: torch.nn.Module, state: dict[str, torch.Tensor], layers: Any, tokens: torch.Tensor, entry: Any,
                 device: torch.device) -> list[str]:
    from graft_core.toolkit.sampling import flux_image_ids as image_ids, flux_pack as pack

    dt = torch.bfloat16
    g = torch.Generator(device="cpu").manual_seed(3)
    latent = torch.randn(1, 16, 64, 64, generator=g)
    kw = dict(hidden_states=pack(latent).to(device, dt), encoder_hidden_states=entry.cross_attn.to(device, dt),
              pooled_projections=entry.pooled.to(device, dt), timestep=torch.full((1,), 0.6, device=device, dtype=dt),
              img_ids=image_ids(64, 64).to(device), txt_ids=torch.zeros(entry.cross_attn.shape[1], 3, device=device),
              guidance=torch.full((1,), 3.5, device=device), return_dict=False)
    names = double_names(net)
    originals = dict(net.attn_processors)
    lines = []
    with torch.inference_mode():
        plain = net(**kw)[0]
        for wt in ("linear", "ease_in"):
            scales = layer_weights(wt, 1.0, 1.0, flux_blocks(len(names)))
            run = attention.IpRun({"ip": layers}, None, device, names, blocks=flux_blocks(len(names)))
            run.latent = (64, 64)
            run.parts = [_part(layers, tokens.to(dt), scales)]
            attention.install(net, run, FluxIpProcessor)
            try:
                ours = net(**kw)[0]
            finally:
                attention.restore(net, originals)
            refs = {n: _reference_processor(state, i, scales[i], device, dt) for i, n in enumerate(names)}
            net.set_attn_processor({n: refs.get(n, p) for n, p in originals.items()})
            try:
                theirs = net(**kw, joint_attention_kwargs={"ip_hidden_states": [tokens.to(dt)]})[0]
            finally:
                attention.restore(net, originals)
            lines.append(f"whole transformer, 19 double blocks, {wt} (block weights {scales[0]:.2f} .. {scales[-1]:.2f}), bf16: ours vs "
                         f"reference {_diff(ours, theirs)}; adapter effect (ours vs plain) max {_stats(ours, plain)[0]:.3e}, "
                         f"mean {_stats(ours, plain)[1]:.3e}")
        lines += _mask_checks(net, layers, tokens.to(dt), names, originals, kw, plain, device)
        after = net(**kw)[0]
    lines.append(f"after restore: {'IDENTICAL' if torch.equal(after, plain) else 'DIFFERENT'} to the plain output; processors "
                 f"{sorted({type(p).__name__ for p in net.attn_processors.values()})}")
    return lines


def _mask_checks(net: torch.nn.Module, layers: Any, tokens: torch.Tensor, names: list[str], originals: dict, kw: dict,
                 plain: torch.Tensor, device: torch.device) -> list[str]:
    """Where a left-half mask (frame 512x512, latent 64x64) lands on the packed image tokens (32x32 patch grid): one
    block's image attention directly, then the whole transformer's output for one call, with the mask on the injection
    only and with the regional composite."""
    blocks = flux_blocks(len(names))
    run = attention.IpRun({"ip": layers}, None, device, names, blocks=blocks)
    run.latent, run.sigma, run.entries, run.b = (64, 64), 1.0, [None], 1
    run.parts = [_part(layers, tokens, [1.0] * len(names), _left_mask(512))]
    q = torch.randn(1, 1024, 3072, generator=torch.Generator().manual_seed(4)).to(device, tokens.dtype)
    acc = run.attend(0, 24, lambda: q)
    left, right = _halves(acc, 32)
    zero = int((acc.view(32, 32, -1)[:, 16:].abs().amax(-1) == 0).sum())
    lines = [f"mask on the packed tokens (left half of the frame -> 32x32 patch grid): block image attention mean |x| left {left:.3e}, "
             f"right {right:.3e}; right-half tokens exactly zero: {zero} of 512"]
    attention.install(net, run, FluxIpProcessor)
    try:
        masked = net(**kw)[0]
    finally:
        attention.restore(net, originals)
    left, right = _halves(masked - plain, 32)
    lines.append(f"one transformer call with the left mask on the injection only, change of the output vs plain: mean |x| left {left:.3e}, "
                 f"right {right:.3e} (the right half changes only through the joint attention of later blocks)")
    attention.install(net, run, FluxIpProcessor)
    regional = RegionalComposite(net, run)
    try:
        composed = net(**kw)[0]
    finally:
        regional.remove()
        attention.restore(net, originals)
    left, right = _halves(composed - plain, 32)
    same = int((composed.view(32, 32, -1)[:, 16:] == plain.view(32, 32, -1)[:, 16:]).all(-1).sum())
    lines.append(f"the same call with the regional composite ({regional.passes} extra pass): change vs plain mean |x| left {left:.3e}, "
                 f"right {right:.3e}; right-half tokens exactly equal to plain: {same} of 512 (the rest: the mask's boundary column)")
    return lines


def _vision(encoder: Path, image: torch.Tensor, device: torch.device) -> tuple[list[str], torch.Tensor]:
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    from graft_control.ipadapter import reference as ref
    from graft_control.loaders.clip_vision import clip_vision_descriptor, load_clip_vision

    d = clip_vision_descriptor(encoder, sha256="0" * 64, dtype="fp16")
    ours = load_clip_vision(d).to(device)
    pixels = ref.prepare(image.float(), int(d["config"]["image_size"]), "center").to(device)
    with torch.inference_mode():
        embeds = ref.encode(ours, pixels, False)
    lines = [f"vision: {d['subtype']} encoder ({d['config_source']} config), image_size {d['config']['image_size']}, embeds {tuple(embeds.shape)}"]
    try:
        theirs = CLIPVisionModelWithProjection.from_pretrained(str(encoder.parent), torch_dtype=torch.float16, local_files_only=True,
                                                               use_safetensors=True).to(device).eval()
        proc = CLIPImageProcessor.from_pretrained(str(encoder.parent), local_files_only=True)
        arr = (image[0].clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        their_px = proc(images=arr, return_tensors="pt").pixel_values.to(device)
        with torch.inference_mode():
            same_px = theirs(pixel_values=pixels.half()).image_embeds.float()
            theirs_full = theirs(pixel_values=their_px.half()).image_embeds.float()
        cos = float(torch.nn.functional.cosine_similarity(embeds.flatten(), theirs_full.flatten(), dim=0))
        lines.append(f"vision loader vs from_pretrained, same pixels: {_diff(embeds, same_px)}; with preparation vs CLIPImageProcessor: "
                     f"embeds cosine {cos:.5f}, pixel mean abs diff {float((pixels - their_px).abs().mean()):.3e}")
        del theirs
    except Exception as exc:  # noqa: BLE001 - the differential reports what it could not load
        lines.append(f"vision reference not run: {type(exc).__name__}: {exc}")
    del ours
    return lines, embeds


def differential(net: torch.nn.Module, ip: Path, encoder: Path, device: torch.device, image: torch.Tensor, entry: Any) -> list[str]:
    from safetensors.torch import load_file

    state = load_file(str(ip))
    proj_d, layers_d = ipadapter_descriptors(ip, sha256="0" * 64)
    lines = _projection(state, proj_d, device)
    vision_lines, embeds = _vision(encoder, image, device)
    lines += vision_lines
    proj = load_ip_projection({**proj_d, "dtype": "fp32"}).to(device)
    with torch.inference_mode():
        tokens = proj(embeds.float())  # [1, 16, 4096]
    layers32 = load_ip_layers({**layers_d, "dtype": "fp32"}).to(device)
    lines += _block(state, layers32, tokens, device)
    del layers32
    layers = load_ip_layers(layers_d).to(device)
    lines += _transformer(net, state, layers, tokens, entry, device)
    del layers, proj
    torch.cuda.empty_cache()
    return lines
