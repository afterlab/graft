"""Model files Graft offers to download for ControlNet and its preprocessors: the ones the shipped workflows ask for, where one size does not
fit every card in several. Of those that fit an input Graft offers the largest one that fits the card
(`graft models declared` lists them).
"""

import graft as g

# Licence: name, page (empty: the page of the files) and a note, where there is more to say than its sentence in graft.licences.
_CONTROLNET = ("openrail", "https://huggingface.co/lllyasviel/ControlNet-v1-1", "")
_APACHE = ("apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0", "")
# Its model card and its authors' GitHub table disagree, so Graft says both (a licence with words of its own).
_UNSETTLED = {"name": "apache-2.0 or cc-by-nc-4.0", "url": "https://huggingface.co/depth-anything/DA3-LARGE-1.1", "terms": "limits",
              "plain": "Commercial use is not settled: the model card names Apache-2.0, the authors' GitHub table CC BY-NC 4.0"}

# A repository at a commit, with (id, title, kind, arch, file, size, sha256) of each file and what else its declaration says.
_FILES = (
    ("comfyanonymous/ControlNet-v1-1_fp16_safetensors", "ab830a51c5c573a5b85bfdbaa3ae0ab7e1baf5f7", _CONTROLNET, (
        ("controlnet-sd15-canny", "ControlNet Canny for SD 1.5", "controlnet", "sd15",
         "control_v11p_sd15_canny_fp16.safetensors", 722601100,
         "8932b66e15aae835b3490dbf989f56c253104cee08a88bf21283762f557c9f10"),
    )),
)
for _repo, _revision, (_name, _url, _note), _rows in _FILES:
    _license = {"name": _name, "url": _url or f"https://huggingface.co/{_repo}", "note": _note}
    for _id, _title, _kind, _arch, _path, _size, _sha, *_more in _rows:
        g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, license=_license, **dict(*_more),
                        huggingface={"repo": _repo, "revision": _revision, "patterns": [_path]},
                        files=[{"path": _path, "size": _size, "sha256": _sha}])

# Folders, and files that get a name of their own here: (id, title, kind, arch, folder, licence, where the files are), then the files.
_LINKS = (
    (("depth-anything-v2-small", "Depth Anything V2 small", "annotator", "depth_anything_v2", False, _APACHE,
      "https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf/resolve/5426e4f0f36572d16453bbda7a8389317b1bef99/"), (
        ("depth_anything_v2_small.safetensors", "model.safetensors", 99173660,
         "3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70"),
    )),
    # The multi-view checkpoint Solve cameras reads (the splat training templates).
    (("depth-anything-3-large-1.1", "Depth Anything 3 Large 1.1", "annotator", "depth_anything_3", False, _UNSETTLED,
      "https://huggingface.co/depth-anything/DA3-LARGE-1.1/resolve/0e109ae307c5982f319a67cf6f9f99ccdc0ec97c/"), (
        ("da3_large_1.1.safetensors", "model.safetensors", 1643843860,
         "739905c423cf0d6ccaf9e61a8401d82ba1ac32d7f4d3ee6dca8f92b377633f64"),
    )),
)
for (_id, _title, _kind, _arch, _folder, _licence, _base), _files in _LINKS:
    if not isinstance(_licence, dict):
        _name, _url, _note = _licence
        _licence = {"name": _name, "url": _url or _base.split("/resolve/")[0], "note": _note}
    g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, folder=_folder, license=_licence,
                    files=[{"path": _path, "url": _base + _at, "size": _size, "sha256": _sha} for _path, _at, _size, _sha in _files])
