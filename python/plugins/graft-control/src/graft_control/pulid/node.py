"""ApplyPuLID: a face's identity on SDXL or FLUX.1 conditioning (PuLID v1.1 for SDXL, v0.9 for FLUX.1).

Per reference image: the largest face is detected and embedded (ArcFace, raw embedding), aligned and parsed, and its grey
face-only view goes through EVA02-CLIP (`prepare`); the IDFormer turns the id vector (ArcFace + normalised EVA embedding)
and the EVA hidden states into 32 id tokens; several references are read together (their id tokens and features
concatenated, as the release does). Zero inputs give the uncond tokens for the negative side. Every entry gets an
`ip_adapter` record: on SDXL (family `pulid_sdxl`) the tokens with the release's zero padding and the orthogonal method
(`fidelity`: 8 zero tokens, ortho_v2; `style`: 16 zero tokens, ortho); on FLUX (`pulid_flux`) the tokens for the
cross attentions after the double and single blocks.
"""

from __future__ import annotations

from dataclasses import replace

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_control.face import analysis
from graft_control.face import models as fm
from graft_control.ipadapter import extension
from graft_control.ipadapter.records import FLUX_CA, ORTHO, ORTHO_V2, PULID_SDXL, IpAdapter, with_adapter_all
from graft_control.preprocess import common as c
from graft_control.pulid import models as pm
from graft_control.pulid import prepare
from graft_core.toolkit.images import mask_of

METHODS = {"fidelity": (8, ORTHO_V2), "style": (16, ORTHO)}
HIDDEN = 5


def _conditioning(value: g.ConditioningValue | None, side: str) -> g.ConditioningValue | None:
    if value is not None and not value.entries:
        raise g.UserError(f"the {side} conditioning has no entries")
    return value


@g.node(
    id="ApplyPuLID",
    version="1.0",
    title="Apply PuLID (SDXL, FLUX.1)",
    category="conditioning/identity",
    keywords=["PuLID", "ApplyPulid", "ApplyPulidFlux", "face id", "identity", "pulid flux"],
    description="Keep a person's face in an SDXL or FLUX.1 render with PuLID: the reference face (ArcFace and EVA02-CLIP features) "
                "becomes id tokens the network attends to. The PuLID file decides the family. SDXL: fidelity keeps the face "
                "closer, style leaves the prompt more room; the release suggests weight 0.8 there, 1.0 on FLUX.",
    type_params={"A": g.arch()},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>", optional=True, description="Receives the uncond id tokens (SDXL CFG); leave unwired for FLUX "
                                                                       "without CFG."),
        In("pulid", "ModelFile<identity_adapter>", label="PuLID", widget=g.w.model("identity_adapter"),
           description="PuLID weights: v1.1 for SDXL or v0.9 for FLUX.1 (safetensors)."),
        In("eva_clip", "ModelFile<clip_vision>", label="EVA02-CLIP", widget=g.w.model("clip_vision"),
           description="EVA02-CLIP-L/14 at 336 px, the face encoder PuLID was trained with: the 336 px s6B release, not the "
                       "224-to-336 one (weights-only pickle or safetensors)."),
        In("image", "Image", description="The reference face; several images are read together."),
        fm.detector_input(),
        fm.recognizer_input(),
        In("face_parser", "ModelFile<annotator>", label="Face parser", optional=True, widget=g.w.model("annotator", "bisenet"),
           description="BiSeNet face parsing (the release's mask of the face). Unwired, an ellipse over the aligned face is used."),
        In("weight", "Float", default=1.0, min=-1.0, max=5.0, step=0.01, widget=g.w.slider(), description="How strongly the face guides: a factor on its attention (1 = as trained, below 0 pushes away)."),
        In("method", "String", default="fidelity", choices=list(METHODS), description="SDXL only: fidelity or style (FLUX ignores it)."),
        In("start_percent", "Float", default=0.0, min=0.0, max=1.0, step=0.01),
        In("end_percent", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("attn_mask", "Mask", optional=True, advanced=True, description="Where the identity applies (frame space)."),
        fm.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("face", "Image")],
    device="gpu",
    models=["pulid", "eva_clip", "face_detector", "face_recognizer", "face_parser"],
)
def apply_pulid(ctx: g.Context, *, positive, negative, pulid: g.ModelFileRef, eva_clip: g.ModelFileRef, image, face_detector,
                face_recognizer, face_parser, weight, method, start_percent, end_percent, attn_mask, device,
                residency: str = "auto") -> dict:
    if not extension.REGISTERED:
        raise g.Unsupported("this graft.core sampler has no extension hook (graft_core.toolkit.sampling): PuLID would be "
                            "ignored, so it is refused")
    positive, negative = _conditioning(positive, "positive"), _conditioning(negative, "negative")
    if method not in METHODS:
        raise g.UserError(f"method must be one of {list(METHODS)}, got {method!r}")
    if not 0.0 <= start_percent <= end_percent <= 1.0:
        raise g.UserError(f"need 0 <= start_percent <= end_percent <= 1, got {start_percent} and {end_percent}")
    run_device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    cuda = run_device.type == "cuda"
    path = ctx.resolve_model(pulid)
    name = pulid.name or path.name
    d = pm.describe(path, sha256=pulid.sha256, name=name, cuda=cuda)
    sdxl = d["family"] == PULID_SDXL
    if not (positive.arch == "sdxl" if sdxl else positive.arch.startswith("flux1")):
        raise g.UserError(f"this PuLID file is for {d['arch']}; the conditioning is {positive.arch}")
    layers_d = g.with_residency(d["layers"], residency)
    eva_path = ctx.resolve_model(eva_clip)
    eva_d = pm.eva_descriptor(eva_path, sha256=eva_clip.sha256, name=eva_clip.name or eva_path.name, dtype="fp16" if cuda else "fp32")

    refs = c.frames_u8(image)
    det, rec, run_on = fm.sessions(ctx, face_detector, face_recognizer, device, residency)
    with ctx.models.use(det, rec, device=run_on):
        faces = []
        for i, frame in enumerate(refs):
            face = analysis.analyse(det.module, rec.module, frame)
            if face is None:
                raise g.UserError(f"image {i}: no face found")
            faces.append(face)
    crops = [prepare.align(f, face.kps) for f, face in zip(refs, faces)]

    parser = None if face_parser is None else pm.parser_entry(ctx, face_parser, residency)
    if parser is None:
        ctx.log.info("no face parser wired: an ellipse over the aligned face stands in for the parse")
    eva_m = ctx.models.get(eva_d["key"], load=lambda: pm.load_eva(eva_d), label=f"{eva_d['name']} (EVA02-CLIP vision)", residency=residency)
    enc = ctx.models.get(d["encoder"]["key"], load=lambda: pm.load_encoder(d["encoder"]), label=f"{name} (IDFormer)", arch=d["arch"],
                         residency=residency)
    used = [e for e in (eva_m, parser) if e is not None]
    with ctx.models.use(*used, device=run_device), torch.inference_mode():
        size = int(eva_m.module.image_size)
        pmod = None if parser is None else parser.module
        inputs = torch.cat([prepare.eva_input(cr, pmod, size) for cr in crops])
        edt = next(eva_m.module.parameters()).dtype
        embed, hidden = eva_m.module(inputs.to(run_device, edt))
        if len(hidden) < HIDDEN:
            raise g.UserError(f"{eva_d['name']}: the encoder gives {len(hidden)} hidden states, PuLID reads {HIDDEN}")
        embed = embed.float()
        vit = embed / embed.norm(p=2, dim=1, keepdim=True)
        arc = torch.from_numpy(np.stack([f.embedding for f in faces])).to(vit.device, torch.float32)
        id_cond = torch.cat([arc, vit], dim=-1)  # [N, 1280]
        x = id_cond.unsqueeze(0) if id_cond.shape[0] > 1 else id_cond
        y = [h.reshape(1, -1, h.shape[-1]).float() for h in hidden[:HIDDEN]]
    with ctx.models.use(enc, device=run_device), torch.inference_mode():
        dt = next(enc.module.parameters()).dtype
        tokens = enc.module(x.to(run_device, dt), [t.to(run_device, dt) for t in y]).float().cpu()
        uncond = enc.module(torch.zeros_like(x).to(run_device, dt), [torch.zeros_like(t).to(run_device, dt) for t in y]).float().cpu()
    if sdxl:
        zeros, how = METHODS[method]
        pad = torch.zeros(1, zeros, tokens.shape[-1])
        tokens, uncond = torch.cat([tokens, pad], dim=1), torch.cat([uncond, pad], dim=1)
    else:
        how = FLUX_CA
    mask = None if attn_mask is None else mask_of(attn_mask).detach().to("cpu", torch.float32)[:1]
    adapter = IpAdapter(model=layers_d, family=d["family"], tokens=tokens, weight=float(weight), start_percent=float(start_percent),
                        end_percent=float(end_percent), mask=mask, method=how)
    ctx.log.info("PuLID %s (%s, %s): %d reference face(s) (score %s), %s%d id tokens, weight %g, window %g-%g%s", name, d["family"],
                 "parsed" if parser is not None else "ellipse mask", len(faces), ", ".join(f"{f.score:.2f}" for f in faces),
                 f"{method}, " if sdxl else "", tokens.shape[1], weight, start_percent, end_percent, "" if mask is None else ", masked")
    face_img = torch.from_numpy(np.stack(crops)).float().div(255.0)
    return {"positive": with_adapter_all(positive, adapter),
            "negative": None if negative is None else with_adapter_all(negative, replace(adapter, tokens=uncond)),
            "face": g.ImageValue(face_img.contiguous())}
