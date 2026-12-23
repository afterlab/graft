"""Imports every node module so one `modules` entry in pyproject collects them all."""

from graft_media import audio_edit_nodes, audio_nodes, compare_nodes, preview_nodes, text_nodes, video_nodes  # noqa: F401
from graft_media import chunk_nodes, edit, interp, sequences, text, typed_nodes  # noqa: F401
from graft_media.material import nodes as material_nodes  # noqa: F401
from graft_media.svg import nodes as svg_nodes  # noqa: F401
