"""Model files Graft offers to download for FLUX.2 and FLUX 3: the ones the shipped workflows ask for, where one size does not
fit every card in several. Of those that fit an input Graft offers the largest one that fits the card
(`graft models declared` lists them).
"""

import graft as g

# Licence: name, page (empty: the page of the files) and what it leaves out.
_FLUX2 = ("flux-dev-non-commercial-license", "https://huggingface.co/black-forest-labs/FLUX.2-dev", "non-commercial use only")
_APACHE = ("apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0", "")
_FLUX3 = ("flux-kommunity-license", "https://huggingface.co/black-forest-labs/flux-3-image-klein",
          "non-commercial use only; the pictures may be used commercially below 5 million USD yearly revenue")

# A repository at a commit, with (id, title, kind, arch, file, size, sha256) of each file and what else its declaration says.
_FILES = (
    ("unsloth/FLUX.2-dev-GGUF", "d9105cfeb7c59853ba7b1857c7f53d1371e38ade", _FLUX2, (
        ("flux2-dev-q4", "FLUX.2 dev (Q4)", "diffusion_model", "flux2.dev",
         "flux2-dev-Q4_K_M.gguf", 19959731168,
         "5f7ac6649e2f5e21a49a6f83931a67530bd887e2d34379c3da1d0f0406501de1"),
        ("flux2-dev-q3", "FLUX.2 dev (Q3)", "diffusion_model", "flux2.dev",
         "flux2-dev-Q3_K_M.gguf", 15829783520,
         "f7bff7c167402f917cdb77c0c619a833415233f2739c67501abc01003e44f57a"),
    )),
    ("Comfy-Org/flux2-dev", "9630c1b4b6e690497ae0c19bb6b1b35d4ebedcb7", _APACHE, (
        ("mistral-small-flux2-fp4", "Mistral Small text encoder for FLUX.2 (4-bit)", "text_encoder", "mistral3_24b",
         "split_files/text_encoders/mistral_3_small_flux2_fp4_mixed.safetensors", 12275678071,
         "1ee1ff334d78228d73049ef0ee4fcd21c1700536b5a45c06547af057f92463a7"),
    )),
    ("Comfy-Org/Flux-2-Klein-4B", "5b3abca5c0dc1ecd4eaf3340868d09063fc1c965", _APACHE, (
        ("flux2-klein-4b", "FLUX.2 klein 4B", "diffusion_model", "flux2.klein4b",
         "split_files/diffusion_models/flux-2-klein-4b.safetensors", 7751105712,
         "ec3d4e733a771f61c052fb4856c48b336c55eaf2c65487c2a1faeb9bbda7a343"),
    )),
    ("unsloth/flux-3-image-klein-GGUF", "12ef13ce920d53f45fe805093910c899668b9e76", _FLUX3, (
        ("flux3-klein-q8", "FLUX 3 Image Klein (Q8)", "diffusion_model", "flux3.klein",
         "flux-3-image-klein-Q8_0.gguf", 6092755872,
         "af562de40a975439a0f55340221bf48c951e2fc5ad0e11df0bdd73c8091eefcf"),
        ("flux3-klein-q4", "FLUX 3 Image Klein (Q4)", "diffusion_model", "flux3.klein",
         "flux-3-image-klein-Q4_K_M.gguf", 3666908064,
         "a0fe17e27da7660832a3ae3fe35b9c5cd0d81566a4ea5ec7bb4a26421d4f8542"),
    )),
)
for _repo, _revision, (_name, _url, _note), _rows in _FILES:
    _license = {"name": _name, "url": _url or f"https://huggingface.co/{_repo}", "note": _note}
    for _id, _title, _kind, _arch, _path, _size, _sha, *_more in _rows:
        g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, license=_license, **dict(*_more),
                        huggingface={"repo": _repo, "revision": _revision, "patterns": [_path]},
                        files=[{"path": _path, "size": _size, "sha256": _sha}])
