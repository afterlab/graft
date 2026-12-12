"""Imports every node module of the plugin so one `modules` entry collects them, and registers the loaders."""

from leaxer_control import loaders  # noqa: F401  (registers the ControlNet model loader)
from leaxer_control.preprocess import canny, depth, lineart, openpose, softedge, tile  # noqa: F401
