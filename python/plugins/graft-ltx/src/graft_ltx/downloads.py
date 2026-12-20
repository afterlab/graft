"""Model files Graft offers to download for LTX-2.5: the ones the shipped workflows ask for, where one size does not
fit every card in several. Of those that fit an input Graft offers the largest one that fits the card
(`graft models declared` lists them).
"""

import graft as g

# Licence: name, page (empty: the page of the files) and what it leaves out.
_LTX = ("ltx-2.x-community-license", "https://huggingface.co/Lightricks/LTX-2.5", "a paid licence from 10 million USD yearly revenue")

# A repository at a commit, with (id, title, kind, arch, file, size, sha256) of each file and what else its declaration says.
_FILES = (
    ("unsloth/LTX-2.5-GGUF", "ac3c540c6025903784336e99b2dc179385c4c3b7", _LTX, (
        ("ltx-25-distilled-q8", "LTX-2.5 distilled 22B (Q8)", "diffusion_model", "ltx2",
         "distilled/ltx-2.5-22b-distilled-Q8_0.gguf", 22779666816,
         "110f262ab19e1580613fd6d0cc9a58b91ddfd79b5dc603d137f4ba3b62a874ba"),
        ("ltx-25-distilled-q4", "LTX-2.5 distilled 22B (Q4)", "diffusion_model", "ltx2",
         "distilled/ltx-2.5-22b-distilled-UD-Q4_K_XL.gguf", 14000234880,
         "55442750eb0013d94fffaa4dadb577c5f4dc07107ec04389d41444f6e517d980"),
        ("ltx-25-distilled-q3", "LTX-2.5 distilled 22B (Q3)", "diffusion_model", "ltx2",
         "distilled/ltx-2.5-22b-distilled-UD-Q3_K_XL.gguf", 12000207232,
         "252fef358340eba8d8a0427641b56e1d034ad1f4f8c307a507b7b265a0f8ff22"),
        ("ltx-25-text-encoder", "Gemma 4 12B text encoder for LTX-2.5", "text_encoder", "gemma4u_12b",
         "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors", 26263858182,
         "ef7243612fdae7a75cb4d5cee9433e81380675fb6c213bd98ae74a9cd16561d1"),
        ("ltx-25-video-vae", "LTX-2.5 video VAE", "vae", "ltx2",
         "vae/ltx-2.5-video-vae-conv-bf16.safetensors", 1452269922,
         "685b06ee3d9b2039647698fc4ea33175112462fc374e2777312c907897dfce8d"),
        ("ltx-25-audio-vae", "LTX-2.5 audio VAE", "vae", "ltx2",
         "vae/ltx-2.5-audio-vae-bf16.safetensors", 364866540,
         "c52733d37f6a7fb7949c3dc0fb468c6cb2169e4d836983a73babb9f0d54837a5"),
    )),
)
for _repo, _revision, (_name, _url, _note), _rows in _FILES:
    _license = {"name": _name, "url": _url or f"https://huggingface.co/{_repo}", "note": _note}
    for _id, _title, _kind, _arch, _path, _size, _sha, *_more in _rows:
        g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, license=_license, **dict(*_more),
                        huggingface={"repo": _repo, "revision": _revision, "patterns": [_path]},
                        files=[{"path": _path, "size": _size, "sha256": _sha}])
