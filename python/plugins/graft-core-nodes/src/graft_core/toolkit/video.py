"""Video: frame guides, tiled and chunked VAE runs, and the ffmpeg program."""

from __future__ import annotations

from graft_core.video.ffmpeg import configured as configured_tool, find_ffmpeg, hint as tool_hint, version as tool_version
from graft_core.video.guides import FRAME_GUIDES, FrameGuides, map_guides, register_guide_mapper
from graft_core.video.tiling import Canvas, device_budget, room_for, spans, temporal_run, tile_weight, tiles

__all__ = ["Canvas", "FRAME_GUIDES", "FrameGuides", "configured_tool", "device_budget", "find_ffmpeg", "map_guides", "register_guide_mapper",
           "room_for", "spans", "temporal_run", "tile_weight", "tool_hint", "tool_version", "tiles"]
