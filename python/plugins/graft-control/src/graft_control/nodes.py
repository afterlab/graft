"""Imports every node module of the plugin so one `modules` entry collects them, and registers the loaders and
the sampler extension."""

from graft_control import downloads as _downloads  # noqa: F401  (the files Graft offers to download)
from graft_control import apply, loaders, sampling  # noqa: F401  (ApplyControlNet, the ControlNet loader, the extension)
from graft_control.loaders import rules  # noqa: F401  (header rules of the SD 1.x control files)
from graft_control.ipadapter import extension, node  # noqa: F401  (ApplyIPAdapter and the ip_adapter extension)
from graft_control.preprocess import (  # noqa: F401
    anime, canny, depth, depth3, lineart, mlsd, normal, openpose, scribble, seg, softedge, solve_cameras, switch, tile,
)
from graft_control.keypoints import nodes as _keypoints  # noqa: F401  (Pose editor, Render pose)
from graft_control.face import nodes as _face  # noqa: F401  (Face similarity)
from graft_control.instantid import node as _instantid  # noqa: F401  (Apply InstantID and the instantid extension)
from graft_control.pulid import node as _pulid  # noqa: F401  (Apply PuLID)
from graft_control.redux import node as _redux  # noqa: F401  (Redux: Load Style Model, Load CLIP Vision, Apply Style Model, style_bias)
