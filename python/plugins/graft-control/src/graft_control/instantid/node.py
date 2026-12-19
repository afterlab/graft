"""ApplyInstantID: a face's identity on SDXL conditioning (InstantID).

The largest face of the reference is detected (SCRFD) and embedded (ArcFace, raw 512-wide embedding); several references
are averaged after projection. The adapter's resampler turns the embedding into 16 tokens (zeros give the uncond
tokens). Every entry gets two records: an IP-Adapter record (family `instantid`, the `ip_adapter` extension's decoupled
cross attention at `ip_weight`) and an IdentityNet record (the `instantid` extension: the ControlNet on the keypoint
map with the tokens as context, at `cn_strength`). The keypoints come from `keypoints` when wired (another pose for the
face) or from the first reference, drawn as the release draws them; the map is an output too.
"""

from __future__ import annotations

from dataclasses import replace

import graft as g
import numpy as np
import torch
from graft import In, Out

from graft_control.controls import Control
from graft_control.face import analysis
from graft_control.face import models as fm
from graft_control.instantid import control as idc
from graft_control.instantid import kps as kpsmap
from graft_control.ipadapter import extension
from graft_control.ipadapter import identity as idw
from graft_control.ipadapter.projection import Resampler, config_from_shapes
from graft_control.ipadapter.records import INSTANTID, IpAdapter, with_adapter
from graft_control.loaders.controlnet import controlnet_descriptor, file_hash, manager_key
from graft_control.preprocess import common as c
from graft_core.toolkit.images import mask_of

PROJ_TAG = "graft_control.instantid_proj"
PROJ_PREFIX, LAYER_PREFIX = "image_proj.", "ip_adapter."
EMBED = 512


def _conditioning(value: g.ConditioningValue | None, side: str) -> g.ConditioningValue | None:
    if value is not None and not value.entries:
        raise g.UserError(f"the {side} conditioning has no entries")
    return value


def describe(path, sha256: str | None, name: str, dtype: str, proj_dtype: str) -> tuple[dict, dict]:
    """`(projection, layers)` descriptors of an InstantID adapter file (`image_proj.*` resampler, `ip_adapter.*` layers)."""
    shapes = idw.shapes_of(path)
    proj_shapes = {k[len(PROJ_PREFIX):]: s for k, s in shapes.items() if k.startswith(PROJ_PREFIX)}
    if "latents" not in proj_shapes or tuple(proj_shapes.get("proj_in.weight", (0, 0)))[1] != EMBED:
        raise g.UserError(f"{name} is not an InstantID adapter (image_proj resampler from a {EMBED}-wide face embedding, ip_adapter "
                          "layers)")
    table = idw.layer_table(shapes, LAYER_PREFIX, "to_k_ip", "to_v_ip")
    layers = idw.layers_descriptor(path, sha256=sha256, family=INSTANTID, arch="sdxl", prefix=LAYER_PREFIX, names=("to_k_ip", "to_v_ip"),
                                   table=table, dtype=dtype, name=name)
    identity = file_hash(path, sha256)
    proj = {"arch": "sdxl", "name": name, "path": str(path), "family": INSTANTID, "dtype": proj_dtype,
            "key": manager_key(identity, proj_dtype, PROJ_TAG), "config": config_from_shapes(proj_shapes, "plus")}
    return proj, layers


def _load_projection(d: dict) -> torch.nn.Module:
    module = idw.empty_module(lambda: Resampler(**d["config"]))
    return idw.assign(module, idw.sub_state(idw.read_state(d["path"]), PROJ_PREFIX), d["dtype"], f"{d['name']} (resampler)")


def face_of(det, rec, frame: np.ndarray, what: str) -> analysis.Face:
    face = analysis.analyse(det, rec, frame)
    if face is None:
        raise g.UserError(f"{what}: no face found")
    return face


@g.node(
    id="ApplyInstantID",
    version="1.1",
    title="Apply InstantID (SDXL)",
    category="conditioning/identity",
    keywords=["InstantID", "ApplyInstantID", "face id", "identity", "face swap prompt", "IdentityNet"],
    description="Keep a person's face in an SDXL render: the reference face's identity drives the UNet (IP-Adapter cross "
                "attention, ip_weight) and the IdentityNet ControlNet follows the face keypoints (cn_strength). Wire keypoint_image "
                "to place the face like another image; lower both weights for more prompt freedom.",
    type_params={"A": g.arch(from_model_file="control_net")},
    inputs=[
        In("positive", "Conditioning<A>"),
        In("negative", "Conditioning<A>", optional=True,
           description="Receives the uncond face tokens and the IdentityNet (the reference behaviour). Unwired, the negative "
                       "runs without either."),
        In("instantid", "ModelFile<identity_adapter>", label="InstantID adapter", widget=g.w.model("identity_adapter"),
           description="The InstantID adapter file (ip-adapter weights: resampler and attention layers; weights-only pickle or "
                       "safetensors)."),
        In("control_net", "ModelFile<controlnet>", label="IdentityNet", widget=g.w.model("controlnet"),
           description="InstantID's ControlNet (SDXL)."),
        In("image", "Image", description="The reference face; several images are averaged."),
        In("keypoint_image", "Image", optional=True, description="Take the face position and pose from this image instead of the reference.", was=["keypoints"]),
        fm.detector_input(),
        fm.recognizer_input(),
        In("ip_weight", "Float", default=0.8, min=0.0, max=3.0, step=0.01, widget=g.w.slider(),
           description="Identity strength in the UNet's cross attention."),
        In("cn_strength", "Float", default=0.8, min=0.0, max=3.0, step=0.01, widget=g.w.slider(),
           description="IdentityNet (keypoint ControlNet) strength."),
        In("start_percent", "Float", default=0.0, min=0.0, max=1.0, step=0.01),
        In("end_percent", "Float", default=1.0, min=0.0, max=1.0, step=0.01),
        In("attn_mask", "Mask", optional=True, advanced=True, description="Where the identity and the keypoint control apply (frame space)."),
        fm.device_input(),
        g.residency_input(),
    ],
    outputs=[Out("positive", "Conditioning<A>"), Out("negative", "Conditioning<A>"), Out("keypoint_image", "Image", was=["keypoints"])],
    device="gpu",
    models=["instantid", "control_net", "face_detector", "face_recognizer"],
)
def apply_instantid(ctx: g.Context, *, positive, negative, instantid: g.ModelFileRef, control_net: g.ModelFileRef, image, keypoint_image,
                    face_detector, face_recognizer, ip_weight, cn_strength, start_percent, end_percent, attn_mask, device,
                    residency: str = "auto") -> dict:
    if not (extension.REGISTERED and idc.REGISTERED):
        raise g.Unsupported("this graft.core sampler has no extension hook (graft_core.toolkit.sampling): InstantID would be "
                            "ignored, so it is refused")
    positive, negative = _conditioning(positive, "positive"), _conditioning(negative, "negative")
    if positive.arch != "sdxl":
        raise g.UserError(f"InstantID guides SDXL conditioning, not {positive.arch}")
    if not 0.0 <= start_percent <= end_percent <= 1.0:
        raise g.UserError(f"need 0 <= start_percent <= end_percent <= 1, got {start_percent} and {end_percent}")
    run_device = torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")
    run_dtype = "fp16" if run_device.type == "cuda" else "fp32"
    ip_path = ctx.resolve_model(instantid)
    proj_d, layers_d = describe(ip_path, instantid.sha256, instantid.name or ip_path.name, "fp16", run_dtype)
    layers_d = g.with_residency(layers_d, residency)
    cn_path = ctx.resolve_model(control_net)
    cn_d = g.with_residency(controlnet_descriptor(cn_path, sha256=control_net.sha256, name=control_net.name or cn_path.name), residency)
    if cn_d["family"] != "sdxl":
        raise g.UserError(f"control_net: InstantID's IdentityNet is a single-type SDXL ControlNet, {cn_d['name']} is {cn_d['family']}")

    refs = c.frames_u8(image)
    det, rec, run_on = fm.sessions(ctx, face_detector, face_recognizer, device, residency)
    with ctx.models.use(det, rec, device=run_on):
        faces = [face_of(det.module, rec.module, f, f"image {i}") for i, f in enumerate(refs)]
        if keypoint_image is not None:
            pose = c.frames_u8(keypoint_image)[0]
            pose_face = face_of(det.module, None, pose, "keypoint_image")
        else:
            pose, pose_face = refs[0], faces[0]
    kmap = kpsmap.draw(pose_face.kps, pose.shape[0], pose.shape[1])

    proj = ctx.models.get(proj_d["key"], load=lambda: _load_projection(proj_d), label=f"{proj_d['name']} (resampler)", arch="sdxl",
                          residency=residency)
    embeds = torch.from_numpy(np.stack([f.embedding for f in faces])).float().unsqueeze(1)  # [N, 1, 512]
    with ctx.models.use(proj, device=run_device), torch.inference_mode():
        dt = next(proj.module.parameters()).dtype
        tokens = proj.module(embeds.to(run_device, dt)).float().mean(0, keepdim=True).cpu()
        uncond = proj.module(torch.zeros_like(embeds[:1]).to(run_device, dt)).float().cpu()

    mask = None
    if attn_mask is not None:
        mask = mask_of(attn_mask).detach().to("cpu", torch.float32)[:1]
    hint = torch.from_numpy(kmap).float().div(255.0).unsqueeze(0)
    adapter = IpAdapter(model=layers_d, family=INSTANTID, tokens=tokens, weight=float(ip_weight), start_percent=float(start_percent),
                        end_percent=float(end_percent), mask=mask)
    ctrl = Control(model=cn_d, family=cn_d["family"], hint=hint, strength=float(cn_strength), start_percent=float(start_percent),
                   end_percent=float(end_percent), resize="crop", mask=mask)

    def side(cond: g.ConditioningValue, toks: torch.Tensor) -> g.ConditioningValue:
        a = replace(adapter, tokens=toks)
        return g.ConditioningValue(arch=cond.arch, entries=[idc.with_identity_control(with_adapter(e, a), ctrl, toks) for e in cond.entries])

    ctx.log.info("InstantID %s + %s: %d reference face(s) (score %s), keypoints from %s, ip_weight %g, cn_strength %g, window %g-%g%s",
                 layers_d["name"], cn_d["name"], len(faces), ", ".join(f"{f.score:.2f}" for f in faces),
                 "keypoint_image" if keypoint_image is not None else "the first reference", ip_weight, cn_strength, start_percent,
                 end_percent, "" if mask is None else ", masked")
    return {"positive": side(positive, tokens), "negative": None if negative is None else side(negative, uncond),
            "keypoint_image": g.ImageValue(hint.contiguous())}
