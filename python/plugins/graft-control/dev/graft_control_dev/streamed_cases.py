"""The annotators, image encoders, adapters and ControlNets on small random weights, for `graft_core_dev.streamed`: each runs as its node,
or the sampler's hook, runs it."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
from graft_core_dev.streamed import network

from graft_control.face.parsing import BiSeNet
from graft_control.ipadapter import reference
from graft_control.ipadapter.projection import ImageProj, Resampler
from graft_control.loaders import t2i_adapter
from graft_control.loaders.ipadapter import IpLayers
from graft_control.preprocess import anime, da3, depth, depth3, edge_nets, lineart, mlsd, networks, pidinet, seg, softedge
from graft_control.pulid import prepare
from graft_control.pulid.encoders import IDFormer, PulidCa
from graft_control.pulid.eva import EvaVision
from graft_control.redux.model import ReduxImageEncoder

CARD = torch.device("cuda")
PICTURE = np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)
CTX: Any = SimpleNamespace(check_cancelled=lambda: None, progress=lambda *_a: None, log=SimpleNamespace(info=lambda *_a: None))


def _noise(*shape: int) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(1)).to(CARD)


def _depth_anything() -> torch.nn.Module:
    from transformers import DepthAnythingConfig, DepthAnythingForDepthEstimation, Dinov2Config

    back = Dinov2Config(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, image_size=56, patch_size=14, out_indices=[1, 2, 3, 4],
                        reshape_hidden_states=False, apply_layernorm=True)
    return DepthAnythingForDepthEstimation(DepthAnythingConfig(backbone_config=back, reassemble_hidden_size=32, neck_hidden_sizes=[8, 8, 8, 8],
                                                               fusion_hidden_size=8)).eval()


def _upernet() -> torch.nn.Module:
    from transformers import ConvNextConfig, UperNetConfig, UperNetForSemanticSegmentation

    back = ConvNextConfig(hidden_sizes=[8, 16, 24, 32], depths=[1, 1, 1, 1], out_features=["stage1", "stage2", "stage3", "stage4"])
    return UperNetForSemanticSegmentation(UperNetConfig(backbone_config=back, hidden_size=16, num_labels=150, auxiliary_in_channels=24)).eval()


def _clip_vision() -> torch.nn.Module:
    from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection

    return CLIPVisionModelWithProjection(CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2,
                                                          image_size=56, patch_size=14, projection_dim=16)).eval()


def _siglip() -> torch.nn.Module:
    from transformers import SiglipVisionConfig, SiglipVisionModel

    return SiglipVisionModel(SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=3, num_attention_heads=2, image_size=56,
                                                patch_size=14)).eval()


def _controlnet(union: bool) -> Any:
    from diffusers import ControlNetModel, ControlNetUnionModel

    wide = (320, 640) if union else (32, 64)  # the union network has 320 channels written in
    cfg = dict(block_out_channels=wide, down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), layers_per_block=1, cross_attention_dim=32,
               attention_head_dim=2, norm_num_groups=8, conditioning_embedding_out_channels=(8, 16), addition_embed_type="text_time",
               addition_time_embed_dim=8, projection_class_embeddings_input_dim=64, transformer_layers_per_block=1)
    more = dict(control_type=[0], control_type_idx=[0]) if union else {}

    def call(net: Any) -> Any:
        hint = _noise(1, 3, 16, 16)
        kw = dict(more, control_type=_noise(1, 6)) if union else {}
        down, mid = net(_noise(1, 4, 8, 8), torch.tensor([500.0]).to(CARD), encoder_hidden_states=_noise(1, 5, 32), conditioning_scale=1.0,
                        controlnet_cond=[hint] if union else hint, return_dict=False,
                        added_cond_kwargs={"text_embeds": _noise(1, 16), "time_ids": _noise(1, 6)}, **kw)
        return [*down, mid]

    return network(lambda: (ControlNetUnionModel if union else ControlNetModel)(**cfg).eval(), call)


def _flux_controlnet() -> torch.nn.Module:
    from diffusers import FluxControlNetModel

    return FluxControlNetModel(patch_size=1, in_channels=16, num_layers=2, num_single_layers=2, attention_head_dim=16, num_attention_heads=2,
                               joint_attention_dim=32, pooled_projection_dim=16, guidance_embeds=True, axes_dims_rope=(4, 6, 6), num_mode=3).eval()


def _flux_control(net: Any) -> Any:
    double, single = net(hidden_states=_noise(1, 16, 16), controlnet_cond=_noise(1, 16, 16), controlnet_mode=torch.tensor([[1]]).to(CARD),
                         conditioning_scale=1.0, encoder_hidden_states=_noise(1, 5, 32), pooled_projections=_noise(1, 16),
                         timestep=torch.tensor([0.5]).to(CARD), img_ids=torch.zeros(16, 3).to(CARD), txt_ids=torch.zeros(5, 3).to(CARD),
                         guidance=torch.tensor([3.5]).to(CARD), return_dict=False)
    return [*double, *single]


CASES = {
    "annotator.hed": network(lambda: networks.HedNet().eval(), lambda m: softedge.hed_edge(m, PICTURE, CARD, False)),
    "annotator.lineart": network(lambda: networks.LineartGenerator(3).eval(), lambda m: lineart.lineart_frames(m, PICTURE[None], 64, CARD, True, CTX)),
    "annotator.lineart_anime": network(lambda: anime.UnetGenerator(ngf=8).eval(), lambda m: anime.anime_lines(m, PICTURE[None], 256, CARD, True, CTX)),
    "annotator.pidinet": network(lambda: edge_nets.PiDiNet().eval(), lambda m: pidinet.pidinet_edge(m, PICTURE, CARD)),
    "annotator.mlsd": network(lambda: edge_nets.MobileV2MLSDLarge().eval(), lambda m: mlsd.mlsd_lines(m, PICTURE, CARD, 0.1, 1.0)),
    "annotator.depth_anything": network(_depth_anything, lambda m: depth.depth_frames(m, PICTURE[None], 56, CARD, CTX)),
    "annotator.depth_anything_3": network(
        lambda: da3.DepthAnything3(da3.Config(64, 4, True, 2, (0, 1, 2, 3), 16, (8, 8, 8, 8))).eval(),
        lambda m: depth3.depth_frames(m, PICTURE[None], 56, CARD, CTX, "inverse", "percentile", True)),
    "annotator.upernet": network(_upernet, lambda m: seg.segment_frames(m, PICTURE[None], 64, CARD, CTX)),
    "annotator.face_parser": network(lambda: BiSeNet().eval(), lambda m: prepare.eva_input(PICTURE, m, 56)),
    "clip_vision": network(_clip_vision, lambda m: [reference.encode(m, _noise(1, 3, 56, 56), plus) for plus in (False, True)]),
    "siglip": network(_siglip, lambda m: m(pixel_values=_noise(1, 3, 56, 56)).last_hidden_state),
    "redux": network(lambda: ReduxImageEncoder(32, 48, 16), lambda m: m(_noise(1, 5, 32))),
    "ipadapter.projection": network(lambda: ImageProj(32, 16, 4), lambda m: m(_noise(1, 32))),
    "ipadapter.resampler": network(lambda: Resampler(64, 2, 1, 4, 32, 16, 64), lambda m: m(_noise(1, 5, 32))),
    "ipadapter.layers": network(lambda: IpLayers([[0, 16, 32], [1, 16, 32]]), lambda m: [x for layer in m.layers for x in layer(_noise(1, 4, 16))]),
    "pulid.eva_clip": network(lambda: EvaVision(56, 14, 64, 22, 2, 96, 32).eval(), lambda m: m(_noise(1, 3, 56, 56))),
    "pulid.idformer": network(lambda: IDFormer(64, 5, 1, 5, 8, 32, 64, 32, 64).eval(), lambda m: m(_noise(1, 32), [_noise(1, 5, 64)] * 5)),
    "pulid.cross_attentions": network(lambda: PulidCa(2, 32, 32, 64), lambda m: [layer(_noise(1, 4, 32), _noise(1, 9, 32)) for layer in m.layers]),
    "controlnet.sdxl": _controlnet(False), "controlnet.union": _controlnet(True), "controlnet.flux": network(_flux_controlnet, _flux_control),
    "t2i_adapter": network(lambda: t2i_adapter.build(3).eval(), lambda m: m(_noise(1, 3, 64, 64))),
}
