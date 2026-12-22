"""Model files Graft offers to download for LTX-2.5 and SANA-Video 2.5: the ones the shipped workflows ask for, where one size does not
fit every card in several. Of those that fit an input Graft offers the largest one that fits the card
(`graft models declared` lists them).
"""

import graft as g

# Licence: name, page (empty: the page of the files) and what it leaves out.
_LTX = ("ltx-2.x-community-license", "https://huggingface.co/Lightricks/LTX-2.5", "a paid licence from 10 million USD yearly revenue")
_APACHE = ("apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0", "")
# SANA-Video 2.5: NVIDIA's card says Apache 2.0 for both models; NVlabs' docs/sana_video25.md puts the few-step model under the MiniMax H3
# Community License, and the repack's card says so too. Graft labels the few-step files with the stricter reading, the base file Apache 2.0
# (docs/families/sana-video-2.5.md).
_SANA_FEWSTEP = ("minimax-h3-community-license", "https://huggingface.co/MiniMaxAI/MiniMax-H3",
                 "not for the EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue")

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
    ("StudioYebisu-ship-it/SANA-Video-2.5-FineQuant-ComfyUI", "f782a16411d7a6ffd121ccb6b2bd5dec80c62e53", _SANA_FEWSTEP, (
        ("sana-video-25-fewstep-int8", "SANA-Video 2.5 few-step (int8)", "diffusion_model", "sana_video25",
         "diffusion_models/sana_video_2.5_fewstep_yebisu_int8.safetensors", 17295146921,
         "f2ed579eaecbc0bf151b59ddc5aae2d57bbedf2451606cd56a2a0a98cf288194"),
    )),
    ("Efficient-Large-Model/SANA-Video_2.5", "dc66470bd7ae70efe0ff527452375bc077ffb278", _SANA_FEWSTEP, (
        ("sana-video-25-fewstep", "SANA-Video 2.5 few-step (bf16)", "diffusion_model", "sana_video25",
         "checkpoints/SANA_Video_2.5_fewstep.safetensors", 33879475152,
         "714cefa9f31165b01e6b7eec2a68bdd362797e65ff7cf4b8cbac8a0cfe791aa3"),
    )),
    ("Efficient-Large-Model/SANA-Video_2.5", "dc66470bd7ae70efe0ff527452375bc077ffb278", _APACHE, (
        ("sana-video-25-base", "SANA-Video 2.5 base (bf16)", "diffusion_model", "sana_video25",
         "checkpoints/SANA_Video_2.5.safetensors", 33835143848,
         "5b3c154976a9bf0a7712c408f2c0f4920a69e6c79025e795f9db296787f1a4c7"),
    )),
)
for _repo, _revision, (_name, _url, _note), _rows in _FILES:
    _license = {"name": _name, "url": _url or f"https://huggingface.co/{_repo}", "note": _note}
    for _id, _title, _kind, _arch, _path, _size, _sha, *_more in _rows:
        g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, license=_license, **dict(*_more),
                        huggingface={"repo": _repo, "revision": _revision, "patterns": [_path]},
                        files=[{"path": _path, "size": _size, "sha256": _sha}])

# Folders: (id, title, kind, arch, folder, licence, where the files are), then the files.
_LINKS = (
    (("sana-video-25-text-encoder", "Qwen3-VL-4B-Instruct text encoder for SANA-Video 2.5", "text_encoder", "qwen3vl_4b", True, _APACHE,
      "https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5/resolve/dc66470bd7ae70efe0ff527452375bc077ffb278/text_encoder/"), (
        ("chat_template.json", "chat_template.json", 5502,
         "6f8a6a55027e3da5160105556cda5dd69f6423f1c32645f6730d32de7773d0c4"),
        ("config.json", "config.json", 1505,
         "edac7703329133edfc53e46ac0081835144c99d7eebf28b71c732694d435224d"),
        ("generation_config.json", "generation_config.json", 269,
         "8469742d1fce0de951c8909b26a2c0c0d8490837ce476efb114da9e0cefc4d44"),
        ("LICENSE", "LICENSE", 11358,
         "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"),
        ("merges.txt", "merges.txt", 1671839,
         "599bab54075088774b1733fde865d5bd747cbcc7a547c5bc12610e874e26f5e3"),
        ("model-00001-of-00002.safetensors", "model-00001-of-00002.safetensors", 4967229296,
         "30a01a0556622645a3cce87b655bbbbbc1f170c196099f1b666c93202c3339a9"),
        ("model-00002-of-00002.safetensors", "model-00002-of-00002.safetensors", 3908490048,
         "046296a2a387efb43b0c997d5833c789604d168834f6e0d3064bf7bb13d002a6"),
        ("model.safetensors.index.json", "model.safetensors.index.json", 64742,
         "58a7841d7bff2548dd91577d216274a83cf1b500bc6a534b809d6c1b1707cf2b"),
        ("preprocessor_config.json", "preprocessor_config.json", 390,
         "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"),
        ("tokenizer_config.json", "tokenizer_config.json", 10868,
         "c2da771801886ad9ae98181793ffd3dfb7f1af30f6f7c6a4e15d7dbba52e2399"),
        ("tokenizer.json", "tokenizer.json", 7032403,
         "a5d85b6dcc535e6b93115a9ef287e6132fdbf30270da6218194ba742261173c7"),
        ("video_preprocessor_config.json", "video_preprocessor_config.json", 385,
         "7768af27c1fafa9cc9011c1dc20067e03f8915e03b63504550e11d5066986d13"),
        ("vocab.json", "vocab.json", 2776833,
         "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    )),
)
for (_id, _title, _kind, _arch, _folder, (_name, _url, _note), _base), _files in _LINKS:
    g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, folder=_folder,
                    license={"name": _name, "url": _url or _base.split("/resolve/")[0], "note": _note},
                    files=[{"path": _path, "url": _base + _at, "size": _size, "sha256": _sha} for _path, _at, _size, _sha in _files])
