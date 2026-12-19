"""A speech node in the shape of an outside plugin: audio and a YAML file in, speaker turns out as lists, the residency input of a model node."""

from __future__ import annotations

import graft as g
from graft import In, Out


@g.node(
    id="SplitSpeakers",
    version="1.0",
    title="Split speakers",
    category="audio/speech",
    keywords=["speakers", "compat"],
    description="Marks who speaks when in a clip. Nothing is loaded: the fixture only has the shape of a model node.",
    inputs=[
        In("audio", "Audio"),
        In("pipeline", "File<application/yaml>", extensions=[".yaml", ".yml"]),
        In("speakers", "Int", default=0, min=0, max=32),
        In("min_speakers", "Int", default=0, min=0, max=32, advanced=True),
        In("overlaps", "Bool", default=False),
        In("label_prefix", "String", default="Speaker ", advanced=True),
        In("starts", "List<Float>", optional=True),
        In("ends", "List<Float>", optional=True),
        g.residency_input(),
    ],
    outputs=[Out("turns", "String"), Out("turn_starts", "List<Float>"), Out("turn_speakers", "List<String>"), Out("speaker_count", "Int")],
    device="gpu", models=["pipeline"],
)
def split_speakers(ctx: g.Context, *, audio, pipeline, speakers, min_speakers, overlaps, label_prefix, starts=None, ends=None,
                   residency: str = "auto") -> dict:
    return {"turns": "", "turn_starts": [], "turn_speakers": [], "speaker_count": int(speakers)}
