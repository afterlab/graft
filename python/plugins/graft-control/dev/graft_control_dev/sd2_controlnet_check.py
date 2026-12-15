"""CPU check that an SD 2.x ControlNet is refused by name. No real file is needed: two tiny safetensors files are written with
the tensor names of the diffusers and the original layout and the 1024-wide cross attention of SD 2.x; the same files at 768
(SD 1.x) must be taken as SD 1.x.

    python -m graft_control_dev.sd2_controlnet_check
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import graft as g
import torch
from safetensors.torch import save_file

from graft_control.loaders import describe_controlnet, detect_controlnet
from graft_core.loading.state_dict import read_header

LAYOUTS = {
    "diffusers": {"controlnet_cond_embedding.conv_in.weight": (16, 3, 3, 3),
                  "down_blocks.0.attentions.0.transformer_blocks.0.attn2.to_k.weight": (320, None)},
    "ldm": {"control_model.input_hint_block.0.weight": (16, 3, 3, 3), "control_model.zero_convs.0.0.weight": (320, 320, 1, 1),
            "control_model.input_blocks.1.1.transformer_blocks.0.attn2.to_k.weight": (320, None)},
}


def problems() -> list[str]:
    found = []
    with tempfile.TemporaryDirectory() as tmp:
        for layout, shapes in LAYOUTS.items():
            def make(cross: int) -> Path:
                path = Path(tmp) / f"{layout}-{cross}.safetensors"
                save_file({k: torch.zeros([cross if n is None else n for n in s], dtype=torch.float16) for k, s in shapes.items()}, path)
                return path

            try:
                describe_controlnet(make(1024), name="control-sd21.safetensors")
                found.append(f"{layout}: an SD 2.x ControlNet was accepted")
            except g.UserError as err:
                print(f"{layout}: {err}")
                if "SD 2.x ControlNet" not in str(err) or "not supported" not in str(err):
                    found.append(f"{layout}: the message does not name SD 2.x: {err}")
            header, _ = read_header(make(768))
            detected = detect_controlnet(header)
            if detected is None or detected.family != "sd15":
                found.append(f"{layout}: 768 wide is not taken as SD 1.x ({detected})")
    return found


if __name__ == "__main__":
    bad = problems()
    for line in bad:
        print("FAIL", line)
    print("ok" if not bad else f"{len(bad)} problem(s)")
    sys.exit(1 if bad else 0)
