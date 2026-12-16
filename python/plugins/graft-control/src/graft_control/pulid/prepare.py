"""PuLID's inputs from one reference face: the ArcFace embedding and the EVA02-CLIP view of the face alone.

As the release prepares them: the face is aligned to the 512 x 512 FFHQ template by its five keypoints (partial affine,
LMedS, grey border), parsed, and the parts that are not the face (background, ears, earring, neck, necklace, cloth, hat: parsing classes 0, 7,
8, 9, 14, 15, 16, 18, the release's list; hair stays) are set to white while the rest turns grey (`0.299 R + 0.587 G + 0.114 B`); that image, resized to the encoder's size (bicubic) and normalised with the
CLIP mean/std, goes to EVA02-CLIP. Without a parsing model an ellipse over the template's face region stands in for the
parse (a coarser mask; the log says so).
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from graft import module_device

from graft_control.face import parsing
from graft_control.pulid import eva

SIZE = 512
FFHQ_512 = np.array([[192.98138, 239.94708], [318.90277, 240.1936], [256.63416, 314.01935], [201.26117, 371.41043],
                     [313.08905, 371.15118]], dtype=np.float32)
BORDER = (132, 133, 135)  # RGB of the release's (135, 133, 132) BGR border
BACKGROUND = (0, 16, 18, 7, 8, 9, 14, 15)
ELLIPSE = ((256, 290), (150, 190))  # centre, semi-axes in the aligned crop: the template's face region


def align(rgb: np.ndarray, kps: np.ndarray) -> np.ndarray:
    """The 512 x 512 FFHQ-aligned crop of a face, uint8 RGB."""
    m = cv2.estimateAffinePartial2D(kps.astype(np.float32), FFHQ_512, method=cv2.LMEDS)[0]
    if m is None:
        raise ValueError("the face keypoints give no alignment")
    return cv2.warpAffine(rgb, m, (SIZE, SIZE), borderMode=cv2.BORDER_CONSTANT, borderValue=BORDER)


def background(crop: torch.Tensor, parser: torch.nn.Module | None) -> torch.Tensor:
    """`[1, 1, 512, 512]` bool: True where the crop (`[1, 3, 512, 512]` 0..1) is not face."""
    if parser is None:
        m = np.zeros((SIZE, SIZE), np.uint8)
        cv2.ellipse(m, ELLIPSE[0], ELLIPSE[1], 0, 0, 360, 1, -1)
        return torch.from_numpy(m == 0)[None, None]
    mean = torch.tensor(parsing.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(parsing.STD).view(1, 3, 1, 1)
    labels = parser(((crop - mean) / std).to(module_device(parser), next(parser.parameters()).dtype)).argmax(1, keepdim=True).cpu()
    return torch.isin(labels, torch.tensor(BACKGROUND))


def eva_input(crop_u8: np.ndarray, parser: torch.nn.Module | None, size: int) -> torch.Tensor:
    """The EVA02-CLIP input `[1, 3, size, size]` float32 of an aligned crop."""
    crop = torch.from_numpy(crop_u8).permute(2, 0, 1).float().div(255.0)[None]
    gray = (0.299 * crop[:, 0:1] + 0.587 * crop[:, 1:2] + 0.114 * crop[:, 2:3]).repeat(1, 3, 1, 1)
    face = torch.where(background(crop, parser), torch.ones_like(crop), gray)
    face = F.interpolate(face, size=(size, size), mode="bicubic", align_corners=False, antialias=True)
    mean = torch.tensor(eva.MEAN).view(1, 3, 1, 1)
    std = torch.tensor(eva.STD).view(1, 3, 1, 1)
    return (face - mean) / std
