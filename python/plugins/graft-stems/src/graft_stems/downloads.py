"""Model files Graft offers to download for stem separation: the ones the shipped workflows ask for, where one size does not
fit every card in several. Of those that fit an input Graft offers the largest one that fits the card
(`graft models declared` lists them).
"""

import graft as g

# Licence: name, page (empty: the page of the files) and what it leaves out.
_DEMUCS = ("mit", "https://github.com/facebookresearch/demucs", "")
_MELBAND = ("not stated by the source", "https://huggingface.co/Kijai/MelBandRoFormer_comfy", "ask its author before commercial use")

# A repository at a commit, with (id, title, kind, arch, file, size, sha256) of each file and what else its declaration says.
_FILES = (
    ("Kijai/MelBandRoFormer_comfy", "7dc5fa7824f1f3089a5c4b130d767004ccc1ed12", _MELBAND, (
        ("mel-band-roformer-vocals", "Mel-Band RoFormer vocals (fp16)", "stems", "mel_band_roformer",
         "MelBandRoformer_fp16.safetensors", 456479072,
         "6119aef379a6c7264e0b37db65ae1e6488b8ca4a00baf56d6d244737b8488226"),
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
    (("htdemucs", "Demucs v4 (htdemucs)", "stems", "demucs", False, _DEMUCS,
      "https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/"), (
        ("955717e8-8726e21a.th", "955717e8-8726e21a.th", 84141911,
         "8726e21a993978c7ba086d3872e7608d7d5bfca646ca4aca459ffda844faa8b4"),
    )),
)
for (_id, _title, _kind, _arch, _folder, (_name, _url, _note), _base), _files in _LINKS:
    g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, folder=_folder,
                    license={"name": _name, "url": _url or _base.split("/resolve/")[0], "note": _note},
                    files=[{"path": _path, "url": _base + _at, "size": _size, "sha256": _sha} for _path, _at, _size, _sha in _files])
