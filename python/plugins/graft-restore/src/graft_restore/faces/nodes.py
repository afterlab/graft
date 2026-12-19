"""RestoreFaces: find the faces of an image, restore each with GFPGAN or RestoreFormer++ and paste it back."""

from __future__ import annotations

from pathlib import Path

import cv2
import graft as g
import numpy as np
import torch
from graft import In, Out
from graft_core.toolkit.images import rgb_of

from graft_restore.faces import align, network, yunet

# Downloads for the face restoration models. The two networks are pickles released on GitHub (no Hugging Face copy is
# pinned), so each file carries its URL; Graft reads them weights-only (kind face_restore). YuNet is the OpenCV Zoo's.
g.declare_model(id="gfpgan-v1-4", title="GFPGAN v1.4 (face restoration)", kind="face_restore", required=False,
                license={"name": "apache-2.0", "url": "https://github.com/TencentARC/GFPGAN/blob/master/LICENSE"},
                files=[{"path": "GFPGANv1.4.pth", "size": 348632874, "sha256": "e2cd4703ab14f4d01fd1383a8a8b266f9a5833dacee8e6a79d3bf21a1b6be5ad",
                        "url": "https://github.com/TencentARC/GFPGAN/releases/download/v1.3.4/GFPGANv1.4.pth"}])
g.declare_model(id="restoreformer-plus-plus", title="RestoreFormer++ (face restoration)", kind="face_restore", required=False,
                license={"name": "apache-2.0", "url": "https://github.com/wzhouxiff/RestoreFormerPlusPlus/blob/main/LICENSE"},
                files=[{"path": "RestoreFormer++.ckpt", "size": 294028815, "sha256": "613fe52805f86bf8c2bffff08ae9f7a0b99f408be1bf221767af6183038be3a2",
                        "url": "https://github.com/wzhouxiff/RestoreFormerPlusPlus/releases/download/v1.0.0/RestoreFormer%2B%2B.ckpt"}])
g.declare_model(id="yunet-2023mar", title="YuNet face detector (ONNX, OpenCV Zoo)", kind="annotator", arch="yunet", required=True,
                license={"name": "mit", "url": "https://huggingface.co/opencv/face_detection_yunet/blob/main/LICENSE"},
                huggingface={"repo": "opencv/face_detection_yunet", "revision": "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310",
                             "patterns": ["face_detection_yunet_2023mar.onnx"]},
                files=[{"path": "face_detection_yunet_2023mar.onnx", "size": 232589,
                        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"}])


def _pick_center(faces: list[yunet.Face], h: int, w: int) -> list[yunet.Face]:
    """The face whose centre is nearest the image centre (the others are left as they are)."""
    cx, cy = w / 2.0, h / 2.0
    return [min(faces, key=lambda f: ((f.box[0] + f.box[2]) / 2 - cx) ** 2 + ((f.box[1] + f.box[3]) / 2 - cy) ** 2)]


def restore_frame(ctx: g.Context, sess, net: network.FaceNet, device: torch.device, frame: np.ndarray, *, fidelity: float, upscale: float,
                  only_center: bool, opacity: float) -> tuple[np.ndarray, int]:
    """`frame` is float32 RGB `[H, W, 3]` in 0..1; returns the restored frame (resized by `upscale`) and the number of faces restored."""
    h, w = frame.shape[:2]
    faces = yunet.detect(sess, np.clip(frame * 255.0 + 0.5, 0, 255).astype(np.uint8))
    if faces and only_center:
        faces = _pick_center(faces, h, w)
    out = frame
    if upscale != 1.0:
        out = cv2.resize(frame, (max(1, round(w * upscale)), max(1, round(h * upscale))), interpolation=cv2.INTER_CUBIC if upscale > 1 else cv2.INTER_AREA)
        out = np.clip(out, 0.0, 1.0)
    for face in faces:
        ctx.check_cancelled()
        crop, m = align.crop(frame, face.kps)
        x = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1)))[None].to(device)
        restored = net.run(x)[0].permute(1, 2, 0).cpu().numpy()
        if fidelity > 0.0:
            restored = restored * (1.0 - fidelity) + crop * fidelity
        out = align.paste(out, restored.astype(np.float32), m, upscale, opacity)
    return np.clip(out, 0.0, 1.0).astype(np.float32), len(faces)


@g.node(
    id="RestoreFaces",
    version="1.0",
    title="Restore faces",
    category="restore/faces",
    keywords=["face restore", "gfpgan", "restoreformer", "face fix", "face enhance", "fix faces", "restoreformer++"],
    description="Find the faces in an image and restore each one with GFPGAN v1.4 or RestoreFormer++ (a single forward pass, no "
                "sampling), then paste it back with a feathered edge. Faces are found with the YuNet detector, aligned to the "
                "FFHQ 512 template and put back through the inverse of the same transform. Fidelity keeps that much of the original "
                "face (0 = the network's result, 1 = the original). Upscale resizes the whole image and pastes the faces at the new "
                "size. Paste blend is the strength of the pasted face (1 = full). Images without a face pass through (resized when "
                "upscale is not 1).",
    inputs=[
        In("image", "Image"),
        In("model", "ModelFile<face_restore>", widget=g.w.model("face_restore"), description="A GFPGAN v1.4 or RestoreFormer++ file."),
        In("face_detector", "ModelFile<annotator>", label="Face detector", widget=g.w.model("annotator", "yunet"),
           description="The YuNet face detector (ONNX, from the OpenCV Zoo)."),
        In("fidelity", "Float", default=0.0, min=0.0, max=1.0, step=0.05, description="How much of the original face to keep."),
        In("upscale", "Float", default=1.0, min=0.25, max=8.0, step=0.25, description="Resize the whole image by this factor."),
        In("only_center_face", "Bool", default=False, label="Only center face", description="Restore only the face nearest the middle of the image."),
        In("paste_blend", "Float", default=1.0, min=0.0, max=1.0, step=0.05, label="Paste blend", description="Strength of the pasted faces."),
        g.residency_input(),
    ],
    outputs=[Out("image", "Image")],
    device="gpu", models=["model"],
    cache="disk",
)
def restore_faces(ctx: g.Context, *, image, model, face_detector, fidelity, upscale, only_center_face, paste_blend, residency: str = "auto") -> dict:
    frames = rgb_of(image)
    det_path = Path(ctx.resolve_model(face_detector))
    sess = yunet.session(det_path)
    entry = network.entry(ctx, model, g.residency_of(residency))
    results, total = [], 0
    with ctx.models.use(entry):
        net: network.FaceNet = entry.module
        for i in range(frames.shape[0]):
            ctx.check_cancelled()
            frame = frames[i].float().cpu().numpy()
            device = next(net.parameters()).device
            out, n = restore_frame(ctx, sess, net, device, frame, fidelity=fidelity, upscale=upscale, only_center=only_center_face, opacity=paste_blend)
            if n == 0:
                ctx.log.warning("image %d: no face found, it passes through%s", i, "" if upscale == 1.0 else " resized only")
            total += n
            results.append(torch.from_numpy(out))
            ctx.progress(i + 1, frames.shape[0], "restore faces")
    ctx.log.info("%s restored %d face(s) in %d image(s)", entry.module.name, total, len(results))
    return {"image": g.ImageValue(torch.stack(results))}
