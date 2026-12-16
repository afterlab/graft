"""Wan VACE (ali-vilab/VACE, Apache-2.0) and Wan 2.2 VACE Fun A14B (aigc-apps/VideoX-Fun, Apache-2.0): the VACE context
branch (a patch embedding of the context video and Wan blocks of its own whose outputs are added to the network's
blocks) as a patch on the shared Wan network, attached at its declared patch points on each call of a VACE network.
Graft ships the reference and control modes: reference pictures and a control video (depth, pose, lines, gray scale
...). The masked inpaint and outpaint modes are not exposed."""
