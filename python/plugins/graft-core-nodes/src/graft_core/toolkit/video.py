"""Video: frame guides, a latent made from another, tiled and chunked VAE runs, and the ffmpeg program."""

from __future__ import annotations

from graft_core.latent.value import with_samples
from graft_core.video.ffmpeg import find_ffmpeg
from graft_core.video.guides import FRAME_GUIDES, FrameGuides, GuideMap, MappedGuide, map_guides, register_guide_mapper
from graft_core.video.tiling import Canvas, spans, temporal_run, tile_weight, tiles

__all__ = ["find_ffmpeg", "spans", "tiles", "with_samples"]
PROVISIONAL = ("Canvas", "FRAME_GUIDES", "FrameGuides", "GuideMap", "MappedGuide", "map_guides", "register_guide_mapper", "temporal_run",
               "tile_weight")
