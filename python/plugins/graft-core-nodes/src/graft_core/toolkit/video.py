"""Video: frame guides, tiled and chunked VAE runs, and the ffmpeg program."""

from __future__ import annotations

from graft_core.video.ffmpeg import find_ffmpeg
from graft_core.video.guides import FRAME_GUIDES, FrameGuides, map_guides, register_guide_mapper
from graft_core.video.tiling import Canvas, device_budget, room_for, spans, temporal_run, tile_weight, tiles

__all__ = ["Canvas", "FRAME_GUIDES", "FrameGuides", "device_budget", "find_ffmpeg", "map_guides", "register_guide_mapper", "room_for",
           "spans", "temporal_run", "tile_weight", "tiles"]
