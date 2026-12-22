"""Model files Graft offers to download for the music families: the ones the shipped workflows ask for, where one size does not
fit every card in several. Of those that fit an input Graft offers the largest one that fits the card
(`graft models declared` lists them).
"""

import graft as g

# Licence: name, page (empty: the page of the files) and what it leaves out.
_MIT = ("mit", "", "")
_APACHE = ("apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0", "")
_ACEFLASH = ("ace-music-v1-flash-community-license", "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE",
             "a product has to name and link ACE Music; a written licence for a music service or above 500,000 USD yearly revenue")
_YUE = ("cc-by-nc-4.0", "https://creativecommons.org/licenses/by-nc/4.0/", "non-commercial use only")
_MUSIC3 = ("minimax-music3-community-license", "https://huggingface.co/MiniMaxAI/MiniMax-Music3",
           "a commercial product has to show the name MiniMax-Music3; permission needed above 20 million USD yearly revenue")
_STABLEAUDIO = ("stable-audio-community", "https://huggingface.co/Comfy-Org/stable-audio-3", "read the licence before commercial use")

# A repository at a commit, with (id, title, kind, arch, file, size, sha256) of each file and what else its declaration says.
_FILES = (
    ("Comfy-Org/ACE-Step-1.5", "371bb1680f8c88d8c1083f6ffb6330d3d55bff76", _MIT, (
        ("ace-step-15-turbo", "ACE-Step 1.5 turbo", "diffusion_model", "ace_step",
         "split_files/diffusion_models/acestep_v1.5_turbo.safetensors", 4787825604,
         "3f6e0797fad420a39bd33979eb6e840e30989e34a3794e843d23b60ec6e422d7"),
    )),
    ("Comfy-Org/MiniMax-Music-3", "9e364ccd290a401561091fb441ed19cd7de92550", _MUSIC3, (
        ("minimax-music3-dit", "MiniMax Music 3 music model (fp16)", "diffusion_model", "minimax_music3",
         "diffusion_models/minimax_music3_dit_fp16.safetensors", 4914197682,
         "45494a2b6b69af115902ff28eaf54118d19067aa54da01000f3e3efce7ba0e34"),
        ("minimax-music3-text-encoder-bf16", "MiniMax Music 3 language model (bf16)", "text_encoder", "minimax_music3",
         "text_encoders/minimax_music3_text_encoder_pruned_bf16.safetensors", 16706629398,
         "e81e469c92af324dc69b77e5a11179e22542a6d628f2b205c8cf6143e510d976"),
        ("minimax-music3-text-encoder-int8", "MiniMax Music 3 language model (int8)", "text_encoder", "minimax_music3",
         "text_encoders/minimax_music3_text_encoder_pruned_int8_convrot.safetensors", 9196611886,
         "010b7416d2336a08c711bc22ee65849c9623069ddb7d89bec011a75699e52014"),
        ("minimax-music3-vae", "MiniMax Music 3 audio decoder", "vae", "minimax_music3",
         "vae/minimax_music3_dav.safetensors", 216696128,
         "2a32155b769be01445fcc2a8663b910fc9e1751e18dc1c3ec528064512d9ef0c"),
    )),
    ("Comfy-Org/stable-audio-3", "75aad8836271cb5a5123fb58304fae5d3bb4b0f9", _STABLEAUDIO, (
        ("stable-audio-3-small-music", "Stable Audio 3 small, music", "diffusion_model", "stable_audio",
         "checkpoints/stable_audio_3_small_music.safetensors", 2270384940,
         "da85866b11b01d0694d990785f6abbd79c8064df1b0e6f8aea52935e0ef84b64", {"also": ["vae"]}),
        ("t5gemma-b", "T5Gemma text encoder", "text_encoder", "t5gemma_b",
         "text_encoders/t5gemma_b_b_ul2.safetensors", 1187264003,
         "1e1eba25be8872edb0d3c6335c6658fd6388e7b14b60da6e454e404cfcd8150e"),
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
    (("ace-step-15-text-encoder", "ACE-Step 1.5 text encoder (Qwen3-Embedding 0.6B)", "text_encoder", "ace_step", True, _APACHE,
      "https://huggingface.co/ACE-Music/Ace-Step1.5/resolve/19671f406d603126926c1b7e2adc169acbcade22/Qwen3-Embedding-0.6B/"), (
        ("added_tokens.json", "added_tokens.json", 707,
         "c0284b582e14987fbd3d5a2cb2bd139084371ed9acbae488829a1c900833c680"),
        ("chat_template.jinja", "chat_template.jinja", 4116,
         "87a2728cb8dc9fe424d624542f6060ec05a1d285ebbec578bb078900e33396b5"),
        ("config.json", "config.json", 1359,
         "bb23c1607cfe059a58d8f0196cf1cebb52082b1056b8e358a579da80a5759420"),
        ("merges.txt", "merges.txt", 1671853,
         "8831e4f1a044471340f7c0a83d7bd71306a5b867e95fd870f74d0c5308a904d5"),
        ("model.safetensors", "model.safetensors", 1191586416,
         "0437e45c94563b09e13cb7a64478fc406947a93cb34a7e05870fc8dcd48e23fd"),
        ("special_tokens_map.json", "special_tokens_map.json", 613,
         "76862e765266b85aa9459767e33cbaf13970f327a0e88d1c65846c2ddd3a1ecd"),
        ("tokenizer.json", "tokenizer.json", 11423705,
         "def76fb086971c7867b829c23a26261e38d9d74e02139253b38aeb9df8b4b50a"),
        ("tokenizer_config.json", "tokenizer_config.json", 5404,
         "443bfa629eb16387a12edbf92a76f6a6f10b2af3b53d87ba1550adfcf45f7fa0"),
        ("vocab.json", "vocab.json", 2776833,
         "ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910"),
    )),
    (("ace-step-15-vae", "ACE-Step 1.5 VAE", "vae", "ace_step", False, _MIT,
      "https://huggingface.co/ACE-Music/Ace-Step1.5/resolve/19671f406d603126926c1b7e2adc169acbcade22/vae/"), (
        ("ace_step_1.5_vae.safetensors", "diffusion_pytorch_model.safetensors", 337431388,
         "da17edb604c40deaf09e9b24974e590d1ca83a374070e5d0884cfa4bed9a99b0"),
    )),
    (("ace-flash-dit", "ACE Music V1 Flash music model", "diffusion_model", "ace_flash", True, _ACEFLASH,
      "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/24af681c6be59f85cca8213a898de2e0b854ea04/dit/"), (
        ("config.json", "config.json", 2580,
         "4a99c114858753c95bc1a11f5a5abcb3b5d3373dd9adbc8c4575ba08682979b4"),
        ("tokenizer/merges.txt", "tokenizer/merges.txt", 3353259,
         "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d"),
        ("tokenizer/tokenizer.json", "tokenizer/tokenizer.json", 12807982,
         "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"),
        ("tokenizer/tokenizer_config.json", "tokenizer/tokenizer_config.json", 16709,
         "49e2b6e395f959f077f1e992b338919c0d4a9732fc6e613995e06557f843500c"),
        ("tokenizer/vocab.json", "tokenizer/vocab.json", 6722759,
         "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003"),
        ("weights.safetensors", "weights.safetensors", 5875962576,
         "338b34787ac0dd4b35310de62f6025bd0a1fd4a33e89daf0aa602cc2f1252db9"),
    )),
    (("ace-flash-lm", "ACE Music V1 Flash language model", "llm", "ace_flash_lm", True, _ACEFLASH,
      "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/24af681c6be59f85cca8213a898de2e0b854ea04/lm/"), (
        ("chat_template.jinja", "chat_template.jinja", 7755,
         "273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80"),
        ("config.json", "config.json", 2671,
         "fc4de93e15cbfeda620e3bc1d9d149005fab6d785988f68235aa57f03a7c9a45"),
        ("loop/config.json", "loop/config.json", 105,
         "f29204824559f53becbb0ac54f29e12ffcc2ea61339c6b63314dbffe9e66a4cf"),
        ("loop/weights.safetensors", "loop/weights.safetensors", 8397032,
         "c89242cc2f040dc5c845f7c200cc2eb699a5158362968727b1d09ee0beb42c75"),
        ("model.safetensors", "model.safetensors", 3896914424,
         "f0349b60748138c2fb4cfade8c14ef9bfb6cb42336664b50470fef64fd213f88"),
        ("preprocessor_config.json", "preprocessor_config.json", 390,
         "27225450ac9c6529872ee1924fcb0962ff5634834f817040f444118116f4e516"),
        ("processor_config.json", "processor_config.json", 1192,
         "d601e2fe0de1bc11852de3aa843f01a1677ca84f4dc743916c9ce4b8d30fb384"),
        ("tokenizer.json", "tokenizer.json", 26084173,
         "180dc437638af067d84fa6fc44cc14a0073785b6451684dd2a0c25115b4814e9"),
        ("tokenizer_config.json", "tokenizer_config.json", 1167,
         "1c1b379d36cfe15f429377390bbd59f8668051231a5e1ffe0ea0ee32ca3f8937"),
    )),
    (("ace-flash-decoder", "ACE Music V1 Flash audio decoder", "vae", "ace_flash", False, _ACEFLASH,
      "https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/24af681c6be59f85cca8213a898de2e0b854ea04/decoder/"), (
        ("ace_music_v1_flash_decoder.safetensors", "weights.safetensors", 724341928,
         "e36eb8810b8eb80ab82de01996c911a3633eeb4b7ddb0c54c7ca469219790d77"),
    )),
    (("moss-soundeffect-v2-dit", "MOSS-SoundEffect v2.0 audio DiT (fp32)", "diffusion_model", "moss_sfx", False, _APACHE, "https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0/resolve/517659da401f2702565ddafda9379efc7ccfc6ab/"), (
        ("moss_soundeffect_v2_dit.safetensors", "transformer/diffusion_pytorch_model.safetensors", 5664274560,
         "bda86e4d6730ff47cea47851d219880191e9d21d4d264b21a6ffe7cb2db9dfb0"),
    )),
    (("moss-soundeffect-v2-text-encoder", "MOSS-SoundEffect v2.0 text encoder (Qwen3-1.7B)", "text_encoder", "qwen3_1.7b", False, _APACHE,
      "https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0/resolve/517659da401f2702565ddafda9379efc7ccfc6ab/"), (
        ("moss_soundeffect_v2_qwen3_1.7b.safetensors", "text_encoder/model-00001-of-00002.safetensors", 3441185608,
         "169ad53ec313c3a34b06c0809216e4fc072cce444a5d4ff2b59690d064130ed5"),
    )),
    (("moss-soundeffect-v2-vae", "MOSS-SoundEffect v2.0 DAC decoder (pickle, read weights-only)", "vae", "moss_sfx", False, _APACHE, "https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0/resolve/517659da401f2702565ddafda9379efc7ccfc6ab/"), (
        ("moss_soundeffect_v2_vae_128d_48k.pth", "vae/vae_128d_48k.pth", 1486465965,
         "07e6139ff33bd21ba8a7a7f40ed24aab13ac0d100cd686f8a9f3e03dc5251cb1"),
    )),
    (("yue2-3b", "YuE2 3B", "music_model", "yue2", True, _YUE,
      "https://huggingface.co/m-a-p/YuE2-3B/resolve/8f24312f187763b9854adeec87e437e2b03bbff1/"), (
        ("config.json", "config.json", 959,
         "ad3477bbef890bf98ae196c1e4b44779494a6231c4ab66f32708eabadf265329"),
        ("generation_config.json", "generation_config.json", 204,
         "ccc842772f029049fadf9b288393bcdd9f79271b361c0f1875ec1218e4ba5170"),
        ("model.safetensors", "model.safetensors", 7261441640,
         "1d55c42c1a9875c34f5d736e15078449992b044e807ce2a138e6cf289a1e59e9"),
        ("qwen.tiktoken", "qwen.tiktoken", 2561218,
         "b2b1b8dfb5cc5f024bafc373121c6aba3f66f9a5a0269e243470a1de16a33186"),
        ("yue2_generation_config.json", "yue2_generation_config.json", 466,
         "203830cebde6e3644eb291925362990d198e66c3b6006cd11f1aaa21904bcc61"),
    )),
    (("yue2-vae", "YuE2 VAE", "vae", "yue2", False, _YUE,
      "https://huggingface.co/m-a-p/YuE2-Vae/resolve/9a63959a7e34304bd31ef7bf9940ba03ee978c51/"), (
        ("yue2_vae.safetensors", "model.safetensors", 530512720,
         "807ce9d5149fa27c5ad3e6582058469852e908f6c5acc8c8aa338e7ab7751346"),
    )),
)
for (_id, _title, _kind, _arch, _folder, (_name, _url, _note), _base), _files in _LINKS:
    g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, folder=_folder,
                    license={"name": _name, "url": _url or _base.split("/resolve/")[0], "note": _note},
                    files=[{"path": _path, "url": _base + _at, "size": _size, "sha256": _sha} for _path, _at, _size, _sha in _files])
