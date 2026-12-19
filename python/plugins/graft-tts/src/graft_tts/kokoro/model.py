"""KModel: Kokoro-82M's forward pass on the vendored network, loaded from the folder Graft downloads."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import graft as g
import torch
from transformers import AlbertConfig

from .istftnet import Decoder
from .modules import CustomAlbert, ProsodyPredictor, TextEncoder

SAMPLE_RATE = 24000
MAX_PHONEMES = 510
COMPONENTS = ("bert", "bert_encoder", "predictor", "text_encoder", "decoder")
# Keys the checkpoint does not carry: positional ids (rebuilt by transformers) and the affine parameters of the AdaIN instance
# norms (`...norm.weight` / `...norm.bias`), which stay at their identity init (1 and 0) as upstream runs them.
_IGNORED_MISSING = re.compile(r"^(bert\.embeddings\.position_ids|.*\.norm\.(weight|bias))$")


class KModel(torch.nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        self.vocab: dict[str, int] = config["vocab"]
        self.bert = CustomAlbert(AlbertConfig(vocab_size=config["n_token"], **config["plbert"]))
        self.bert_encoder = torch.nn.Linear(self.bert.config.hidden_size, config["hidden_dim"])
        self.context_length = self.bert.config.max_position_embeddings
        self.predictor = ProsodyPredictor(style_dim=config["style_dim"], d_hid=config["hidden_dim"], nlayers=config["n_layer"],
                                          max_dur=config["max_dur"], dropout=config["dropout"])
        self.text_encoder = TextEncoder(channels=config["hidden_dim"], kernel_size=config["text_encoder_kernel_size"],
                                        depth=config["n_layer"], n_symbols=config["n_token"])
        self.decoder = Decoder(dim_in=config["hidden_dim"], style_dim=config["style_dim"], dim_out=config["n_mels"],
                               **config["istftnet"])

    def load_components(self, parts: dict[str, dict[str, torch.Tensor]]) -> None:
        """Fill the five sub-networks from the checkpoint's {name: state_dict}; unknown parts, missing or unexpected keys are errors."""
        extra = sorted(set(parts) - set(COMPONENTS))
        if extra:
            raise g.ModelLoadError(f"the Kokoro checkpoint has unexpected parts {extra}; expected {list(COMPONENTS)}")
        for name in COMPONENTS:
            if name not in parts:
                raise g.ModelLoadError(f"the Kokoro checkpoint has no '{name}' part")
            state = {(k[7:] if k.startswith("module.") else k): v for k, v in parts[name].items()}
            try:
                result = getattr(self, name).load_state_dict(state, strict=False)
            except RuntimeError as e:  # a tensor of another shape: a checkpoint of another size, or not Kokoro's
                raise g.ModelLoadError(f"Kokoro '{name}' does not match: {' '.join(str(e).split())}") from None
            missing = [k for k in result.missing_keys if not _IGNORED_MISSING.match(f"{name}.{k}")]
            if missing or result.unexpected_keys:
                raise g.ModelLoadError(f"Kokoro '{name}' does not match: {len(missing)} missing key(s) {missing[:3]}, "
                                       f"{len(result.unexpected_keys)} unexpected {result.unexpected_keys[:3]}")

    @property
    def device(self) -> torch.device:
        return self.bert_encoder.weight.device

    def input_ids(self, phonemes: str) -> torch.Tensor:
        ids = [i for i in (self.vocab.get(p) for p in phonemes) if i is not None]
        if len(ids) + 2 > self.context_length:
            raise g.UserError(f"{len(ids)} phonemes in one piece; Kokoro takes at most {self.context_length - 2}")
        return torch.LongTensor([[0, *ids, 0]]).to(self.device)

    @torch.no_grad()
    def forward(self, phonemes: str, ref_s: torch.Tensor, speed: float = 1.0) -> torch.Tensor:
        """Speech for one piece of phonemes (at most 510) with the style row `ref_s` [1, 256]; float32 samples at 24 kHz."""
        input_ids = self.input_ids(phonemes)
        ref_s = ref_s.to(self.device)
        n = input_ids.shape[-1]
        input_lengths = torch.full((1,), n, device=self.device, dtype=torch.long)
        text_mask = (torch.arange(n, device=self.device).unsqueeze(0) + 1 > input_lengths.unsqueeze(1))
        bert_dur = self.bert(input_ids, attention_mask=(~text_mask).int())
        d_en = self.bert_encoder(bert_dur).transpose(-1, -2)
        s = ref_s[:, 128:]
        d = self.predictor.text_encoder(d_en, s, input_lengths, text_mask)
        x, _ = self.predictor.lstm(d)
        duration = torch.sigmoid(self.predictor.duration_proj(x)).sum(dim=-1) / speed
        pred_dur = torch.round(duration).clamp(min=1).long().reshape(-1)
        indices = torch.repeat_interleave(torch.arange(n, device=self.device), pred_dur)
        align = torch.zeros((n, indices.shape[0]), device=self.device)
        align[indices, torch.arange(indices.shape[0], device=self.device)] = 1
        align = align.unsqueeze(0)
        en = d.transpose(-1, -2) @ align
        f0, noise = self.predictor.F0Ntrain(en, s)
        t_en = self.text_encoder(input_ids, input_lengths, text_mask)
        asr = t_en @ align
        return self.decoder(asr, f0, noise, ref_s[:, :128]).reshape(-1).float()


def read_config(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "config.json").read_text(encoding="utf-8"))


def load_model(folder: Path) -> KModel:
    """KModel from a Kokoro-82M folder (config.json + kokoro-v1_0.pth). The checkpoint is a plain dict of tensors:
    it loads with the restricted unpickler only."""
    weights = folder / "kokoro-v1_0.pth"
    if not weights.is_file():
        raise g.ModelLoadError(f"{folder.name}: kokoro-v1_0.pth not found")
    model = KModel(read_config(folder))
    try:
        parts = torch.load(weights, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001
        raise g.ModelLoadError(f"{weights.name} is not a plain Kokoro checkpoint: {e}") from e
    model.load_components(parts)
    return model.eval()


def load_voice(folder: Path, name: str) -> torch.Tensor:
    """A voice pack [510, 1, 256] (row i = the style for i + 1 phonemes)."""
    path = folder / "voices" / f"{name}.pt"
    if not path.is_file():
        have = sorted(p.stem for p in (folder / "voices").glob("*.pt"))
        raise g.UserError(f"no voice '{name}' in this Kokoro folder; it has {', '.join(have) or 'none'}")
    try:
        pack = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as e:  # noqa: BLE001
        raise g.ModelLoadError(f"voice {name}.pt is not a plain tensor file: {e}") from e
    if not isinstance(pack, torch.Tensor) or pack.dim() != 3 or pack.shape[-1] != 256:
        raise g.ModelLoadError(f"voice {name}.pt is not a [N, 1, 256] voice pack")
    return pack.float()
