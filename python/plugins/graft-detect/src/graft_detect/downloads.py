"""Model files Graft offers to download for the detectors: the ones the shipped workflows ask for, where one size does not
fit every card in several. Of those that fit an input Graft offers the largest one that fits the card
(`graft models declared` lists them).
"""

import graft as g

# Licence: name, page (empty: the page of the files) and what it leaves out.
_ADETAILER = ("apache-2.0", "https://huggingface.co/Bingsu/adetailer",
              "made with ultralytics, which is AGPL-3.0 or a paid licence for commercial software")

# A repository at a commit, with (id, title, kind, arch, file, size, sha256) of each file and what else its declaration says.
_FILES = (
    ("Bingsu/adetailer", "53cc19de382014514d9d4038601d261a7faa9b7b", _ADETAILER, (
        ("face-yolov8m", "Face detector (YOLOv8m)", "detector", None,
         "face_yolov8m.pt", 52026019,
         "717923c19b3f4bbf5250b728f1fa6b2cb72a33aed1d236ea9caf0e21ad943e5f"),
    )),
)
for _repo, _revision, (_name, _url, _note), _rows in _FILES:
    _license = {"name": _name, "url": _url or f"https://huggingface.co/{_repo}", "note": _note}
    for _id, _title, _kind, _arch, _path, _size, _sha, *_more in _rows:
        g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, license=_license, **dict(*_more),
                        huggingface={"repo": _repo, "revision": _revision, "patterns": [_path]},
                        files=[{"path": _path, "size": _size, "sha256": _sha}])
