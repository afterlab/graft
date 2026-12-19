"""What a checkpoint predicts: noise (eps) or velocity (v-pred). Files of different types have no usable average, and a file
written here has to say its type, because the loaders read it from the file.

The type comes from the marker tensors (`v_pred`, `ztsnr`, `edm_vpred.*`), the metadata (`modelspec.prediction_type`) or a YAML with
the file's name beside it (`parameterization: "v"`). An SD 1.x or SDXL file with none of them counts as eps, as in Load checkpoint."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from graft_core.families.sd15.checkpoint import yaml_prediction
from graft_core.loading.sdxl import detect_prediction

METADATA = "modelspec.prediction_type"
_SPOKEN = {"epsilon": "eps", "eps": "eps", "v": "v", "v_prediction": "v", "v-prediction": "v", "vpred": "v", "v_pred": "v"}
_WORDS = {"eps": "noise (eps", "v": "velocity (v-pred", "edm_v": "velocity (EDM v-pred"}
_SDXL = "model.diffusion_model.label_emb.0.0.weight"  # pooled text and size ids: 2816 inputs
_SD15 = "model.diffusion_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight"  # cross attention: 768 inputs


@dataclass(frozen=True)
class Prediction:
    kind: str  # eps | v | edm_v, empty when the file does not say
    ztsnr: bool = False
    source: str = ""  # what said so; empty when eps is only assumed

    @property
    def words(self) -> str:
        return f"{_WORDS[self.kind]}, {self.source or 'it has no v_pred marker'})"


def read(path, table: Mapping, metadata: Mapping) -> Prediction:
    if "edm_vpred.sigma_max" in table:
        return Prediction("edm_v", source="from its edm_vpred marker")
    marked = detect_prediction(table)
    if marked.kind == "v":
        return Prediction("v", marked.ztsnr, "from its v_pred marker")
    if said := _SPOKEN.get(str(metadata.get(METADATA, "")).strip().lower()):
        return Prediction(said, "ztsnr" in table, "from its metadata")
    if said := yaml_prediction(path):
        return Prediction(said, "ztsnr" in table, "from the YAML beside it")
    assumed = (any(k in table and len(table[k].shape) == 2 and table[k].shape[1] == width for k, width in ((_SDXL, 2816), (_SD15, 768))))
    return Prediction("eps") if assumed else Prediction("")


def conflict(a, other, role: str) -> str | None:
    """Why `other` cannot be merged with `a` (two sources), or None."""
    pa, pb = a.prediction, other.prediction
    if not pa.kind or not pb.kind or pa.kind == pb.kind:
        return None
    text = (f"these files have different prediction types: Checkpoint A {a.path.name} predicts {pa.words} and {role} {other.path.name} predicts {pb.words}. "
            "Their average is not a usable model; merge files of one type.")
    for s in (a, other):
        if s.prediction.kind == "eps" and not s.prediction.source:
            text += (f" If {s.path.name} is a v-pred model without the marker, put a file {s.path.stem}.yaml with the line "
                     'parameterization: "v" beside it.')
    return text


def notes(a, others: list) -> list[str]:
    """Log lines about types that could not be read and about another noise schedule."""
    unread = [s.path.name for s in (a, *others) if not s.prediction.kind]
    out = [f"the prediction type of {' and '.join(unread)} cannot be read from the file, so it was not compared"] if unread else []
    for s in others:
        if a.prediction.kind == s.prediction.kind == "v" and a.prediction.ztsnr != s.prediction.ztsnr:
            has, lacks = (a, s) if a.prediction.ztsnr else (s, a)
            out.append(f"{has.path.name} is marked zero-terminal SNR and {lacks.path.name} is not; the new file keeps the setting of {a.path.name}")
    return out


def markers(pred: Prediction, table: Mapping) -> list[str]:
    """Marker tensors the new file needs so that loaders read the same type from it."""
    return ["v_pred"] if pred.kind == "v" and "v_pred" not in table else []
