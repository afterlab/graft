"""Header rules of every Wan transformer file, in one table because the first rule that matches wins: a network with
branches of its own (Animate, S2V, HuMo, VACE, Fun, SCAIL-2, InfiniteTalk) also has every tensor of the plain Wan network,
so the plain rules come last. `subtype` names the variant below the family (`wan21` + `i2v14b` is `wan21.i2v14b`): what a
loader takes and what an example's open slot asks for. The Wan 2.2 A14B text-to-video experts have the shapes of Wan 2.1
T2V 14B, the VACE Fun experts those of VACE 14B and MAGREF those of I2V 14B; the registry tells them apart by the file name
(`wan_lineage` in crates/graft-registry/src/models/detect.rs)."""

from __future__ import annotations

from typing import Any

import graft as g

PREFIXES = ["", "model.diffusion_model.", "diffusion_model."]
SMALL, LARGE, TI2V = 1536, 5120, 3072  # network widths: 1.3B, 14B / A14B, TI2V 5B
_HEAD = ("head.modulation", [1, 2, None])
_PLAIN = [_HEAD, ("time_projection.1.weight", [None, None]), ("text_embedding.0.weight", [None, 4096])]
_HUMO_AUDIO = ("audio_proj.audio_proj_glob_1.layer.weight", [None, None])
_CLIP = ("img_emb.proj.1.weight", [None, None])
TALK_AUDIO = [("audio_proj.proj1.weight", [None, None]), ("audio_proj.proj1_vf.weight", [None, None]),
              ("blocks.0.audio_cross_attn.q_linear.weight", [None, None]), ("blocks.0.audio_cross_attn.kv_linear.weight", [None, None])]


def tensors(items: list[tuple[str, list]]) -> list[dict[str, Any]]:
    return [{"name": name, "shape": shape} for name, shape in items]


def _dit(arch: str, subtype: str | None, what: str, width: int | None, channels: int, *extra: tuple[str, list]) -> dict[str, Any]:
    patch = ("patch_embedding.weight", [width, channels, 1, 2, 2])
    return g.model_rule("diffusion_model", arch=arch, subtype=subtype, prefixes=PREFIXES, description=what, tensors=tensors([patch, *extra]))


ANIMATE = _dit("wan21.animate", None, "Wan 2.2 Animate DiT (character animation)", None, 36,
               ("pose_patch_embedding.weight", [None, 16, 1, 2, 2]), ("motion_encoder.dec.direction.weight", [None, None]),
               ("face_adapter.fuser_blocks.0.linear2.weight", [None, None]))
ANIMATE2 = _dit("wan21.animate2", None, "Wan 2.2 Animate-2 DiT (in-context motion transfer)", None, 36,
                ("blocks.0.block.self_attn.q.weight", [None, None]), ("blocks.0.block.cross_attn.k_img.weight", [None, None]))
S2V = _dit("wan21.s2v", None, "Wan 2.2 S2V DiT (speech to video)", None, 16, ("casual_audio_encoder.weights", [1, None, 1, 1]),
           ("audio_injector.injector.0.q.weight", [None, None]), ("frame_packer.proj.weight", [None, 16, 1, 2, 2]))
INFINITETALK = _dit("wan21.infinitetalk", None, "Wan 2.1 I2V 14B with the InfiniteTalk audio branch", None, 36, *TALK_AUDIO)
HUMO = [_dit("wan21", "humo17b", "Wan HuMo 17B", LARGE, 36, _HUMO_AUDIO, _HEAD),
        _dit("wan21", "humo1_7b", "Wan HuMo 1.7B", SMALL, 16, _HUMO_AUDIO, _HEAD)]
SCAIL2 = g.model_rule("diffusion_model", arch="wan21", subtype="scail2", prefixes=PREFIXES, description="SCAIL-2 (Wan 2.1 14B)",
                      tensors=tensors([("patch_embedding_pose.weight", [None, 20, 1, 2, 2]),
                                       ("patch_embedding_mask.weight", [None, None, 1, 2, 2]), _HEAD]))
VACE = [_dit("wan21", f"vace{size}", f"Wan 2.1 VACE {label}", width, 16, ("vace_patch_embedding.weight", [None, 96, 1, 2, 2]), _HEAD)
        for size, label, width in (("1_3b", "1.3B", SMALL), ("14b", "14B", LARGE))]
FUN = [_dit(arch, subtype, f"Wan 2.2 Fun {what}", None, channels, (name, shape), _HEAD) for arch, subtype, what, channels, name, shape in (
    ("wan21", "fun_control_a14b", "Control A14B", 52, "ref_conv.weight", [None, 16, 2, 2]),
    ("wan22", "fun_control5b", "Control 5B", 148, "ref_conv.weight", [None, 48, 2, 2]),
    ("wan21", "fun_camera_a14b", "Control-Camera A14B", 36, "control_adapter.conv.weight", [None, None, 2, 2]),
    ("wan22", "fun_camera5b", "Control-Camera 5B", 100, "control_adapter.conv.weight", [None, None, 2, 2]))]
# The plain network. Both image-to-video kinds take 36 channels: Wan 2.1 also projects the picture's CLIP features (its
# first-last-frame release with a position table), the Wan 2.2 A14B experts do not.
PLAIN = [_dit("wan21", "t2v1_3b", "Wan 2.1 T2V 1.3B DiT", SMALL, 16, *_PLAIN),
         _dit("wan21", "t2v14b", "Wan 2.1 T2V 14B / 2.2 T2V A14B DiT", LARGE, 16, *_PLAIN),
         _dit("wan21", "flf2v14b", "Wan 2.1 FLF2V 14B DiT", None, 36, ("img_emb.emb_pos", [1, None, None]), _CLIP, *_PLAIN),
         _dit("wan21", "i2v14b", "Wan 2.1 I2V 14B DiT", None, 36, _CLIP, *_PLAIN),
         _dit("wan21", "a14b_i2v", "Wan 2.2 I2V A14B DiT", None, 36, *_PLAIN),
         _dit("wan22", "ti2v5b", "Wan 2.2 TI2V 5B DiT", None, 48, *_PLAIN)]
