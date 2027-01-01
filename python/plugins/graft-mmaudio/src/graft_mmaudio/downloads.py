"""Model files Graft offers to download for MMAudio: the ones the shipped workflows ask for, where one size does not
fit every card in several. Of those that fit an input Graft offers the largest one that fits the card
(`graft models declared` lists them).
"""

import graft as g

# Licence: name, page (empty: the page of the files) and a note, where there is more to say than its sentence in graft.licences.
_CCBYNC = ("cc-by-nc-4.0", "https://creativecommons.org/licenses/by-nc/4.0/", "")
_MIT = ("mit", "", "")
_DFN = ("apple-amlr", "https://huggingface.co/apple/DFN5B-CLIP-ViT-H-14-378", "")

# A repository at a commit, with (id, title, kind, arch, file, size, sha256) of each file and what else its declaration says.
_FILES = (
    ("hkchengrex/MMAudio", "eb13a1a98fdbec91753775c57b074ccdfc60587c", _CCBYNC, (
        ("mmaudio-large-44k-v2", "MMAudio large, 44 kHz", "mmaudio", "mmaudio_44k",
         "weights/mmaudio_large_44k_v2.pth", 4122474715,
         "a6bf693424fbd4ce0244fff8c412347714d5ac586e28dbeffadfa0f2b647af74", {"needs": ["mmaudio-vae-44k", "bigvgan-v2-44k", "mmaudio-synchformer", "dfn5b-clip"]}),
        ("mmaudio-vae-44k", "MMAudio audio VAE, 44 kHz", "mmaudio", None,
         "ext_weights/v1-44.pth", 1221942998,
         "ab6cc15dc31947675f75c950c41f4dcfd0d6d1817555ac871f809ec388e4651a"),
        ("mmaudio-synchformer", "Synchformer for MMAudio", "mmaudio", None,
         "ext_weights/synchformer_state_dict.pth", 950058171,
         "8aff082f2df5c3bc52759db0c865c7ee772ae6400b860d1b7e90413f2defb67c"),
    )),
    ("nvidia/bigvgan_v2_44khz_128band_512x", "95a9d1dcb12906c03edd938d77b9333d6ded7dfb", _MIT, (
        ("bigvgan-v2-44k", "BigVGAN v2 vocoder, 44 kHz", "mmaudio", None,
         "bigvgan_generator.pt", 489041291,
         "d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357"),
    )),
    ("apple/DFN5B-CLIP-ViT-H-14-378", "01b771ed0d1395ca5ffdd279897d665ebe00dfd2", _DFN, (
        ("dfn5b-clip", "DFN5B CLIP for MMAudio", "mmaudio", None,
         "open_clip_pytorch_model.bin", 3947081637,
         "c07a17b547d461c60a3cce5062b26bf8545b13de602c4c59d8490361eb716033"),
    )),
)
for _repo, _revision, (_name, _url, _note), _rows in _FILES:
    _license = {"name": _name, "url": _url or f"https://huggingface.co/{_repo}", "note": _note}
    for _id, _title, _kind, _arch, _path, _size, _sha, *_more in _rows:
        g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, license=_license, **dict(*_more),
                        huggingface={"repo": _repo, "revision": _revision, "patterns": [_path]},
                        files=[{"path": _path, "size": _size, "sha256": _sha}])
