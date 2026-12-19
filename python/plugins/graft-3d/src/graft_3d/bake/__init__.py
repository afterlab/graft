"""Mesh baking in plain torch: UV unwrap, triangle rasteriser, multi-view render, texture projection and
back-projection with seam padding.

Everything works on CPU and CUDA tensors and follows the device of its inputs. Conventions:

* Meshes are tensors: ``vertices`` [V, 3] float, ``faces`` [F, 3] long. UVs live on their own index buffer:
  ``uvs`` [T, 2] and ``uv_faces`` [F, 3] (face ``f`` corner ``k`` uses ``uvs[uv_faces[f, k]]``).
* Cameras follow OpenGL: the camera looks down its -Z axis, Y is up, clip space is [-1, 1]^3. Image row 0 is the top.
* UV (0, 0) is the bottom-left corner of a texture and v grows upward (OBJ/glTF-reader convention); texture row 0 holds
  v = 1. Images and textures are [H, W, C] float tensors.
"""

from .camera import Camera, look_at, orbit_cameras, orthographic, perspective
from .project import UVMaps, back_project, clean_edges, fill_along, fill_holes, fill_surface, pad_seams, uv_maps
from .raster import interpolate, rasterize
from .render import Views, render_views, sample_texture, vertex_normals
from .unwrap import Unwrap, box_unwrap, uv_unwrap

__all__ = [
    "Camera",
    "UVMaps",
    "Unwrap",
    "Views",
    "back_project",
    "box_unwrap",
    "clean_edges",
    "fill_along",
    "fill_holes",
    "fill_surface",
    "interpolate",
    "look_at",
    "orbit_cameras",
    "orthographic",
    "pad_seams",
    "perspective",
    "rasterize",
    "render_views",
    "sample_texture",
    "uv_maps",
    "uv_unwrap",
    "vertex_normals",
]
