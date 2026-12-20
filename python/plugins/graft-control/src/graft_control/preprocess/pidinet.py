"""PiDiNet soft edges: the ControlNet soft-edge annotator's second network (white edges on black).

Weights are the `table5_pidinet` checkpoint (pickled state dict, `module.` prefixes accepted) or the same tensors as
safetensors. The input is fed as BGR in 0..1, like the reference preprocessor.
"""

from __future__ import annotations

from pathlib import Path

import graft as g
import numpy as np
import torch

from graft_core.toolkit.weights import read_state_dict
from graft_control.preprocess.edge_nets import PiDiNet

TAG = "pidinet"
g.model_rule("annotator", subtype="pidinet", description="PiDiNet soft edges", tensors=[{"name": "init_block.weight"}, {"name": "block1_1.conv1.weight"}])


def build(path: Path) -> torch.nn.Module:
    state = read_state_dict(path)
    if "init_block.weight" not in state or "block1_1.conv1.weight" not in state:
        raise g.UserError(f"{path.name} is not a PiDiNet annotator (expected init_block and block1_1..block4_4 tensors)")
    net = PiDiNet(inplane=int(state["init_block.weight"].shape[0]), dil=int(state["dilations.0.conv1.weight"].shape[0]))
    try:
        net.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise g.ModelLoadError(f"{path.name} does not fit the PiDiNet network: {str(exc).splitlines()[0][:200]}") from exc
    return net.eval().requires_grad_(False)


def pidinet_edge(net: torch.nn.Module, frame: np.ndarray, device: torch.device) -> np.ndarray:
    """One `[h, w, 3]` uint8 RGB frame -> `[h, w]` float edge strength 0..1."""
    x = torch.from_numpy(np.ascontiguousarray(frame[:, :, ::-1]).astype(np.float32) / 255.0).permute(2, 0, 1)[None].to(device)
    return net(x)[0, 0].float().cpu().numpy()
