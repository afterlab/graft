"""CT5 differential: this plugin's IP-Adapter pieces against diffusers' implementation of the same releases.

diffusers (a dependency of the plugin) carries the reference projection models (`ImageProjection`,
`IPAdapterPlusImageProjection`, converted from the release files by its own converter) and the reference decoupled
attention processor (`IPAdapterAttnProcessor2_0`). Compared, with the same weights and inputs:

1. the image projections (base and plus) on random encoder outputs, fp32;
2. one cross-attention layer's output: our processor (the layer's own processor + the image attention) against the
   reference processor, fp32 and fp16 (with the reference's own fp16-vs-fp32 floor);
3. the whole UNet with every layer's adapter weights, ours installed by `attention.install` against diffusers'
   processors built by its converter from the same file (this checks the layer order), fp16;
4. the vision side: our loader + preparation against transformers' `from_pretrained` model + `CLIPImageProcessor`
   on a real reference (the loader alone with the same pixels, then preparation included).

Dev tooling; no node imports it. The UNet's processors are restored before it returns.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch

from leaxer_control.ipadapter import attention
from leaxer_control.loaders.ipadapter import ipadapter_descriptors, load_ip_layers, load_ip_projection

LAYER = "down_blocks.2.attentions.1.transformer_blocks.0.attn2.processor"


def _split(path: Path) -> dict[str, dict[str, torch.Tensor]]:
    from safetensors.torch import load_file

    sd = load_file(str(path))
    return {"image_proj": {k[len("image_proj."):]: v for k, v in sd.items() if k.startswith("image_proj.")},
            "ip_adapter": {k[len("ip_adapter."):]: v for k, v in sd.items() if k.startswith("ip_adapter.")}}


def _diff(a: torch.Tensor, b: torch.Tensor) -> str:
    d = (a.float() - b.float()).abs()
    return f"max abs diff {float(d.max()):.3e}, mean {float(d.mean()):.3e} (reference max |x| {float(b.float().abs().max()):.3e})"


def _part(layers, tokens: torch.Tensor, n_layers: int) -> attention.Part:
    rows = torch.arange(tokens.shape[0], device=tokens.device)
    scales = torch.ones(n_layers, tokens.shape[0], device=tokens.device)
    return attention.Part(layers, rows, tokens, scales, [True] * n_layers, [None], tokens.shape[0])


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))


def _vision(encoder: Path, photo: torch.Tensor, device: torch.device) -> list[str]:
    from transformers import CLIPImageProcessor, CLIPVisionModelWithProjection

    from leaxer_control.ipadapter import reference as ref
    from leaxer_control.loaders.clip_vision import clip_vision_descriptor, load_clip_vision

    theirs = CLIPVisionModelWithProjection.from_pretrained(str(encoder.parent), torch_dtype=torch.float16, local_files_only=True,
                                                           use_safetensors=True).to(device).eval()
    ours = load_clip_vision(clip_vision_descriptor(encoder, dtype="fp16")).to(device)
    mine_px = ref.prepare(photo, 224, "center").to(device)
    hf_px = CLIPImageProcessor()(images=[(photo[0].clamp(0, 1) * 255).round().byte().numpy()], return_tensors="pt").pixel_values.to(device)
    lines = []
    for label, a_px, b_px in (("loader, same pixels", mine_px, mine_px), ("loader + preparation", mine_px, hf_px)):
        a, b = ours(pixel_values=a_px.half(), output_hidden_states=True), theirs(pixel_values=b_px.half(), output_hidden_states=True)
        lines.append(f"vision {label}: image_embeds {_diff(a.image_embeds, b.image_embeds)}, cosine {_cosine(a.image_embeds, b.image_embeds):.6f}; "
                     f"penultimate hidden states cosine {_cosine(a.hidden_states[-2], b.hidden_states[-2]):.6f}")
    lines.append(f"pixels: ours vs CLIPImageProcessor {_diff(mine_px, hf_px)}")
    del theirs, ours
    torch.cuda.empty_cache()
    return lines


@torch.inference_mode()
def differential(unet: torch.nn.Module, plus: Path, base: Path, encoder: Path, device: torch.device, photo: torch.Tensor) -> list[str]:
    from diffusers.models.attention_processor import AttnProcessor2_0, IPAdapterAttnProcessor2_0

    out: list[str] = []
    g = torch.Generator(device="cpu").manual_seed(7)
    unet_dtype = next(unet.parameters()).dtype
    for path, kind, shape in ((base, "base", (2, 1024)), (plus, "plus", (2, 257, 1280))):
        reference = unet._convert_ip_adapter_image_proj_to_diffusers(_split(path)["image_proj"], low_cpu_mem_usage=False).float().to(device)
        proj_d, _ = ipadapter_descriptors(path, dtype="fp32")
        ours = load_ip_projection(proj_d).to(device)
        x = torch.randn(*shape, generator=g).to(device)
        out.append(f"projection {kind} ({type(reference).__name__} vs {type(ours).__name__}), fp32: {_diff(ours(x), reference(x))}")

    names = attention.cross_attention_names(unet)
    index = names.index(LAYER)
    attn16 = unet.get_submodule(LAYER[: -len(".processor")])
    weights = _split(plus)["ip_adapter"]
    number = sorted({int(k.split(".")[0]) for k in weights})[index]
    hidden = torch.randn(2, 1024, attn16.to_q.in_features, generator=g).to(device)
    context = torch.randn(2, 77, 2048, generator=g).to(device)
    tokens = torch.randn(2, 16, 2048, generator=g).to(device)
    out.append(f"one layer: {LAYER} (layer {index} of {len(names)}, release layer number {number}), scale 0.7")
    floor = None
    for dt in (torch.float32, torch.float16):
        attn = copy.deepcopy(attn16).to(dt) if dt != unet_dtype else attn16
        _, layers_d = ipadapter_descriptors(plus, dtype="fp32" if dt == torch.float32 else "fp16")
        layers = load_ip_layers(layers_d).to(device)
        ref = IPAdapterAttnProcessor2_0(hidden_size=attn.to_q.out_features, cross_attention_dim=2048, num_tokens=(16,), scale=0.7).to(device, dt)
        ref.to_k_ip[0].weight.copy_(weights[f"{number}.to_k_ip.weight"])
        ref.to_v_ip[0].weight.copy_(weights[f"{number}.to_v_ip.weight"])
        run = attention.IpRun({"plus": layers}, None, device, names)
        run.parts = [_part(layers, tokens.to(dt), len(names))]
        run.parts[0].scales.mul_(0.7)
        mine = attention.IpProcessor(AttnProcessor2_0(), run, index)(attn, hidden.to(dt), context.to(dt))
        theirs = ref(attn, hidden.to(dt), encoder_hidden_states=(context.to(dt), [tokens.to(dt)]))
        out.append(f"  {str(dt)[6:]}: ours vs reference {_diff(mine, theirs)}")
        if dt == torch.float32:
            floor = theirs
        else:
            out.append(f"  float16 reference vs float32 reference (precision floor): {_diff(theirs, floor)}")

    _, layers_d = ipadapter_descriptors(plus, dtype="fp16" if unet_dtype == torch.float16 else "bf16")
    layers = load_ip_layers(layers_d).to(device)
    originals = dict(unet.attn_processors)
    x = torch.randn(2, 4, 64, 64, generator=g).to(device, unet_dtype)
    t = torch.tensor([500.0, 500.0], device=device)
    ctx16, tok16 = context.to(unet_dtype), tokens.to(unet_dtype)
    added = {"text_embeds": torch.randn(2, 1280, generator=g).to(device, unet_dtype),
             "time_ids": torch.tensor([[512, 512, 0, 0, 512, 512]] * 2, device=device, dtype=unet_dtype)}
    try:
        plain = unet(x, t, encoder_hidden_states=ctx16, added_cond_kwargs=added).sample
        run = attention.IpRun({"plus": layers}, None, device, names)
        run.latent = (64, 64)
        run.parts = [_part(layers, tok16, len(names))]
        attention.install(unet, run)
        mine = unet(x, t, encoder_hidden_states=ctx16, added_cond_kwargs=added).sample
        procs = unet._convert_ip_adapter_attn_to_diffusers([_split(plus)], low_cpu_mem_usage=False)
        unet.set_attn_processor({k: v.to(device, unet_dtype) if isinstance(v, torch.nn.Module) else v for k, v in procs.items()})
        theirs = unet(x, t, encoder_hidden_states=(ctx16, [tok16]), added_cond_kwargs=added).sample
        out.append(f"whole UNet, every layer at scale 1, {str(unet_dtype)[6:]}: ours vs diffusers {_diff(mine, theirs)}; "
                   f"adapter effect (ours vs no adapter) {_diff(mine, plain)}")
        attention.restore(unet, originals)
        again = unet(x, t, encoder_hidden_states=ctx16, added_cond_kwargs=added).sample
        out.append(f"after restore vs before: {'IDENTICAL' if torch.equal(again, plain) else _diff(again, plain)}")
    finally:
        attention.restore(unet, originals)
    return out + _vision(encoder, photo, device)
