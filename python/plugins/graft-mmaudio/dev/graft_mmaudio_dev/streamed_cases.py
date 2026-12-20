"""MMAudio for `graft_core_dev.streamed`: a tiny flow transformer and CLIP, the other networks at their real size, as the node runs them."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch
from graft_core_dev.streamed import network

from graft_mmaudio import load, pipeline as pl, vocoder
from graft_mmaudio.clip.model import Clip
from graft_mmaudio.clip.tokenizer import SimpleTokenizer
from graft_mmaudio.net import sequence_config as sc
from graft_mmaudio.synchformer.synchformer import Synchformer
from graft_mmaudio.vae.vae import get_my_vae
from graft_mmaudio_dev import check


def _build(mode: str) -> torch.nn.Module:
    clip = Clip(check.TINY_CLIP)
    for p in clip.parameters():
        p.data.normal_(0, 0.05)
    vae = get_my_vae(mode)
    vae.remove_weight_norm()
    return load.Bundle(SimpleNamespace(seq=sc.CONFIG_16K if mode == "16k" else sc.CONFIG_44K), check.tiny_net(mode, mode == "44k"), clip,  # type: ignore[arg-type]
                       Synchformer(), vae, vocoder.load(mode, vocoder.build(mode).state_dict())).eval().requires_grad_(False)


def _run(bundle: Any) -> torch.Tensor:
    card, seq, frames = torch.device("cuda"), pl.sequence(bundle.variant.seq, 1.0), check.frames(25)
    net, tok = bundle.net, SimpleTokenizer()
    net.update_seq_lengths(seq.latent_seq_len, seq.clip_seq_len, seq.sync_seq_len)
    clip = pl.encode_clip(bundle.clip, pl.clip_input(frames, 25.0, seq).to(card))
    sync = pl.encode_sync(bundle.sync, pl.sync_input(frames, 25.0, seq).to(card), seq)
    cond = net.preprocess_conditions(clip, sync, pl.encode_text(bundle.clip, tok, "rain"))
    empty = net.get_empty_conditions(1, negative_text_features=pl.encode_text(bundle.clip, tok, "music"))
    latent = pl.sample(net, cond, empty, seed=1, steps=2, cfg=4.5, dtype=torch.float32, device=card)
    return pl.decode(bundle.vae, bundle.vocoder, latent[:, :8], 4000)


CASES = {f"mmaudio.{mode}": network(lambda mode=mode: _build(mode), _run) for mode in ("16k", "44k")}
