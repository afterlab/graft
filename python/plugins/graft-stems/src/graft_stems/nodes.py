"""Stem separation nodes: SeparateStems (BS-RoFormer, Mel-Band RoFormer), DemucsStems (Demucs v4) and Recombine."""

from __future__ import annotations

from pathlib import Path

import graft as g
import torch
from graft import In, Out

from graft_core.toolkit import audio as ops
from graft_stems import audio as au
from graft_stems import downloads as _downloads  # noqa: F401  (the files Graft offers to download)

AUDIO = "Audio"
CATEGORY = "audio/stems"
PRECISIONS = ["fp32", "fp16", "bf16"]
# htdemucs_ft is four files, one per source; each is named by the first eight hex digits of its signature, in drums, bass, other,
# vocals order (the order of the weight rows of upstream's htdemucs_ft bag).
FT_SIGNATURES = ("f7e0c4bc", "d12395a8", "92cfc3b6", "04573f0d")
DEMUCS_SOURCES = ["drums", "bass", "other", "vocals", "guitar", "piano"]

g.model_rule("stems", arch="bs_roformer", description="BS-RoFormer stem separation checkpoint",
             tensors=[{"name": "band_split.to_features.0.1.weight", "shape": [-1, -1]}, {"name": "final_norm.gamma", "shape": [-1]},
                      {"name": "mask_estimators.0.to_freqs.0.0.0.weight", "shape": [-1, -1]}])
g.model_rule("stems", arch="mel_band_roformer", description="Mel-Band RoFormer stem separation checkpoint",
             tensors=[{"name": "band_split.to_features.0.1.weight", "shape": [-1, -1]}, {"name": "layers.0.0.norm.gamma", "shape": [-1]},
                      {"name": "mask_estimators.0.to_freqs.0.0.0.weight", "shape": [-1, -1]}])


def _device(ctx: g.Context) -> torch.device:
    return torch.device(ctx.device) if ctx.device is not None else torch.device("cpu")


def _autocast(device: torch.device, precision: str):
    if precision == "fp32" or device.type != "cuda":
        return torch.autocast(device_type="cpu", enabled=False)
    return torch.autocast(device_type="cuda", dtype=torch.float16 if precision == "fp16" else torch.bfloat16)


def _model_key(prefix: str, model) -> str:
    return f"graft.stems.{prefix}:{model.sha256 or Path(model.path)}"


@g.node(
    id="SeparateStems",
    version="1.1",
    title="Separate stems (RoFormer)",
    category=CATEGORY,
    keywords=["stems", "vocals", "instrumental", "karaoke", "bs-roformer", "mel-band roformer", "separate", "isolate"],
    description="Split a track into one stem and the rest with a BS-RoFormer or Mel-Band RoFormer checkpoint (architecture read from "
                "the file; a vocals model gives vocals and the instrumental). Works at 44.1 kHz in overlapping chunks; the "
                "outputs are 44.1 kHz stereo (a mono checkpoint runs on each channel by itself). Settings the file cannot tell (STFT hop, chunk length) come from the architecture's "
                "defaults or a YAML with the same name next to the weights. Runs offline.",
    inputs=[
        In("audio", AUDIO),
        In("model", "ModelFile<stems>", widget=g.w.model("stems")),
        In("chunk_size", "Int", default=0, min=0, max=4_000_000, advanced=True,
           description="Samples per chunk at 44.1 kHz; 0 uses the checkpoint's default (352,800 for Mel-Band RoFormer)."),
        In("overlap", "Int", default=0, min=0, max=16, advanced=True, description="Chunks overlapping each sample; 0 uses the default (2)."),
        In("dtype", "String", default="auto", choices=["auto", *PRECISIONS], widget=g.w.select(), advanced=True,
           description="auto is fp32, which matches the reference; fp16 and bf16 are faster and use less memory.", was=["precision"]),
        g.residency_input(),
    ],
    outputs=[Out("stem", AUDIO), Out("remainder", AUDIO)],
    view=g.views.stems(["stem", "remainder"]),
    device="gpu", models=["model"],
    cache="memory",
)
def separate_stems(ctx: g.Context, *, audio, model, chunk_size, overlap, dtype, residency: str = "auto") -> dict:
    dtype = "fp32" if dtype == "auto" else dtype
    from graft_stems.roformer import load

    path = Path(model.path)
    mix = au.to_model_input(audio)
    entry = ctx.models.get(_model_key("roformer", model), arch="roformer", label=model.name or path.name,
                           load=lambda: load.build(path)[0], residency=residency)
    net = entry.module
    meta = load.settings(net.cfg, path)
    chunk = int(chunk_size) or int(meta["audio"].get("chunk_size", 352800))
    ov = int(overlap) or int(meta.get("inference", {}).get("num_overlap", 2))
    device = _device(ctx)
    with ctx.models.use(entry, device=device):
        def run(x):
            with torch.no_grad(), _autocast(device, dtype):
                # A mono checkpoint runs on each channel by itself ([2, 1, chunk]), so the stem keeps the clip's stereo picture.
                return net(x) if net.channels == 2 else net(x.transpose(0, 1)).transpose(0, 1)

        stem = au.demix(run, mix, chunk=chunk, overlap=ov, device=device, cancel=ctx.check_cancelled,
                        progress=lambda i, n: ctx.progress(i, n, "separate"))
    ctx.log.info("%s (%s): %.1f s in chunks of %d, overlap %d", model.name or path.name, net.cfg.arch, mix.shape[-1] / au.RATE, chunk, ov)
    return {"stem": au.audio_value(stem), "remainder": au.audio_value(mix - stem)}


def _demucs_files(path: Path) -> tuple[list[Path], list[list[float]] | None]:
    """The checkpoint files of a model: one file, or the four of htdemucs_ft found next to the one chosen."""
    sig = path.name.split("-")[0]
    if sig not in FT_SIGNATURES:
        return [path], None
    files = []
    for s in FT_SIGNATURES:
        found = sorted(path.parent.glob(f"{s}-*.th"))
        if not found:
            raise g.UserError(f"htdemucs_ft needs its four files in one folder; {s}-*.th is missing next to {path.name}")
        files.append(found[0])
    return files, [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def _load_demucs(files: list[Path]):
    from graft_stems.demucs import states

    models = []
    for f in files:
        try:
            models.append(states.build_model(states.load_package(f)))
        except states.UnsafeCheckpoint as e:
            raise g.UserError(f"{f.name}: {e}") from None
    return torch.nn.ModuleList(models)


@g.node(
    id="DemucsStems",
    version="1.0",
    title="Separate stems (Demucs)",
    category=CATEGORY,
    keywords=["demucs", "htdemucs", "drums", "bass", "vocals", "other", "guitar", "piano", "stems", "separate"],
    description="Split a track into drums, bass, other and vocals with Demucs v4 (htdemucs; htdemucs_ft when its four files sit in "
                "one folder), or into six with htdemucs_6s, which also fills guitar and piano. With a four-source model guitar and "
                "piano are silent. Outputs are 44.1 kHz stereo. Checkpoints are read without importing the demucs package. Runs offline.",
    inputs=[
        In("audio", AUDIO),
        In("model", "ModelFile<stems>", widget=g.w.model("stems")),
        In("shifts", "Int", default=1, min=0, max=10, advanced=True,
           description="Random time shifts averaged per segment; 0 is faster, more is slightly better."),
        In("overlap", "Float", default=0.25, min=0.0, max=0.9, step=0.05, advanced=True, description="Share of a segment that the next one covers again, 0 to 0.9."),
        In("seed", "Seed", default=g.seed("fixed", 0), widget=g.w.seed(), advanced=True, description="Draws the time shifts."),
        g.residency_input(),
    ],
    outputs=[Out(name, AUDIO) for name in DEMUCS_SOURCES],
    view=g.views.stems(list(DEMUCS_SOURCES)),
    device="gpu", models=["model"],
    cache="memory",
)
def demucs_stems(ctx: g.Context, *, audio, model, shifts, overlap, seed, residency: str = "auto") -> dict:
    from graft_stems.demucs import apply

    path = Path(model.path)
    files, weights = _demucs_files(path)
    mix = au.to_model_input(audio)
    entry = ctx.models.get(_model_key("demucs", model), arch="demucs", label=model.name or path.name, load=lambda: _load_demucs(files),
                           residency=residency)
    device = _device(ctx)
    ref = mix.mean(0)
    norm = mix - ref.mean()
    scale = float(ref.std()) or 1.0
    norm = norm / scale
    with ctx.models.use(entry, device=device):
        models = list(entry.module)
        out = apply.apply_model(models, weights, norm.unsqueeze(0).to(device), shifts=int(shifts), overlap=float(overlap),
                                seed=int(seed), device=device, cancel=ctx.check_cancelled)[0].cpu()
    out = out * scale + ref.mean()
    names = list(models[0].sources)
    result = {}
    for name in DEMUCS_SOURCES:
        x = out[names.index(name)] if name in names else torch.zeros_like(mix)
        result[name] = au.audio_value(x)
    ctx.log.info("%s: %s, %.1f s", model.name or path.name, "+".join(names), mix.shape[-1] / au.RATE)
    return result


@g.node(
    id="Recombine",
    version="1.0",
    title="Recombine stems",
    category=CATEGORY,
    keywords=["remix", "stems together", "mute", "solo", "karaoke", "stem gain", "mixdown"],
    description="Mix separated stems back together, each with its own gain in dB (-96 mutes it). Stems that are not connected are "
                "left out. With prevent clip a sum above full scale is scaled down as a whole.",
    inputs=[
        *[In(name, AUDIO, optional=True) for name in DEMUCS_SOURCES],
        *[In(f"{name}_gain", "Float", label=f"{name.capitalize()} gain (dB)", default=0.0, min=-96.0, max=24.0, step=0.1)
          for name in DEMUCS_SOURCES],
        In("prevent_clip", "Bool", label="Prevent clipping", default=True),
    ],
    outputs=[Out("audio", AUDIO)],
    device="cpu",
)
def recombine(ctx: g.Context, *, prevent_clip, **kw) -> dict:
    parts, gains, rate = [], [], 0
    for name in DEMUCS_SOURCES:
        a = kw.get(name)
        if a is None:
            continue
        w = a.waveform[0] if a.waveform.ndim == 3 else a.waveform
        r = int(a.sample_rate)
        rate = rate or r
        parts.append(ops.resample(w.detach().float().cpu(), r, rate))
        gains.append(float(kw.get(f"{name}_gain", 0.0)))
    if not parts:
        raise g.UserError("connect at least one stem")
    try:
        mixed = ops.mix(parts, rate, gains_db=gains, prevent_clip=bool(prevent_clip))
    except ops.AudioError as e:
        raise g.UserError(str(e)) from None
    return {"audio": g.AudioValue(waveform=mixed.unsqueeze(0).contiguous(), sample_rate=rate)}
