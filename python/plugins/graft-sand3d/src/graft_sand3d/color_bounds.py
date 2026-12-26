# Copyright 2026 Sandflow. Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License. You may obtain a copy of the
# License at http://www.apache.org/licenses/LICENSE-2.0. Distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#
# Adapted for Graft from Sandflow-ai/comfyui-dust @ f8e4e27d0223bf06ceb3b13ec54a0f1e89e71abe, execute/color_bounds.py (Apache-2.0),
# itself from Sandflow's evaluation harness. Unchanged.
# Runs in the confined worker (bpy).
"""Bound finite RGB channels without changing colour spaces or accepting malformed colours."""
from functools import wraps

import numpy as np


def bound_rgb(value):
    if isinstance(value, np.ndarray) and value.dtype.kind in "fiu":
        return np.where(np.isfinite(value), np.clip(value, 0, 1), value)
    if isinstance(value, (tuple, list)) and len(value) == 3 and all(
        isinstance(channel, (int, float)) and not isinstance(channel, bool) for channel in value
    ):
        return type(value)(min(1, max(0, channel)) if isinstance(channel, int) or np.isfinite(channel) else channel
                           for channel in value)
    return value


def bounded_function(function):
    @wraps(function)
    def wrapped(*args):
        return bound_rgb(function(*args))

    return wrapped
