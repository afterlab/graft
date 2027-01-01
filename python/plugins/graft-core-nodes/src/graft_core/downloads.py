"""Model files Graft offers to download for the families of this pack: the ones the shipped workflows ask for, where one size does not
fit every card in several. Of those that fit an input Graft offers the largest one that fits the card
(`graft models declared` lists them).
"""

import graft as g

# Licence: name, page (empty: the page of the files) and a note, where there is more to say than its sentence in graft.licences.
_SD15 = ("creativeml-openrail-m", "https://huggingface.co/spaces/CompVis/stable-diffusion-license", "")
_SDXL = ("openrail++", "https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/blob/main/LICENSE.md", "")
_FLUX1 = ("flux-1-dev-non-commercial-license", "https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md", "")
_APACHE = ("apache-2.0", "https://www.apache.org/licenses/LICENSE-2.0", "")
_QWEN = ("qwen-research", "https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE", "")
# The file in Anima's repository is Qwen's own, byte for byte.
_QWEN3_06B = ("apache-2.0", "https://huggingface.co/Qwen/Qwen3-0.6B-Base", "")
_KREA2 = ("krea-2-community-license", "https://huggingface.co/krea/Krea-2-Turbo/blob/main/LICENSE.pdf", "")
_KREA2EDIT = ("krea-2-identity-edit-v2-license", "https://huggingface.co/conradlocke/krea2-identity-edit/blob/main/LICENSE_V2.md", "")
_ANIMA = ("circlestone-labs-non-commercial-license", "https://huggingface.co/circlestone-labs/Anima", "")
_H3 = ("minimax-h3-community-license", "https://huggingface.co/MiniMaxAI/MiniMax-H3", "")
_H3IMAGE = ("minimax-h3-image-community-license", "https://huggingface.co/MiniMaxAI/MiniMax-H3-Image", "")
_MAGREF = ("apache-2.0", "https://github.com/MAGREF-Video/MAGREF", "")
_MIT = ("mit", "", "")
_VITPOSE = ("apache-2.0", "https://huggingface.co/Kijai/vitpose_comfy", "")
_IDEOGRAM46 = ("ideogram-4-6-non-commercial",
               "https://huggingface.co/ideogram-ai/Ideogram-4.6-dev/blob/main/model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL", "")
_YOLO10 = ("agpl-3.0", "https://huggingface.co/jameslahm/yolov10m", "")

# A repository at a commit, with (id, title, kind, arch, file, size, sha256) of each file and what else its declaration says.
_FILES = (
    ("Comfy-Org/stable-diffusion-1.5", "9cfd069101959ca3828bf9c04a4419870832b74f", _SD15, (
        ("sd15", "Stable Diffusion 1.5 (fp16)", "checkpoint", "sd15",
         "v1-5-pruned-emaonly-fp16.safetensors", 2132696762,
         "e9476a13728cd75d8279f6ec8bad753a66a1957ca375a1464dc63b37db6e3916"),
    )),
    ("stabilityai/stable-diffusion-xl-base-1.0", "462165984030d82259a11f4367a4eed129e94a7b", _SDXL, (
        ("sdxl-base", "SDXL 1.0 base", "checkpoint", "sdxl",
         "sd_xl_base_1.0.safetensors", 6938078334,
         "31e35c80fc4829d14f90153f4c74cd59c90b779f6afe05a74cd6120b893f7e5b"),
    )),
    ("city96/FLUX.1-dev-gguf", "3c60ac659f4b1f2ab3ca8bd4488272069b36a148", _FLUX1, (
        ("flux1-dev-q8", "FLUX.1 dev (Q8)", "diffusion_model", "flux1.dev",
         "flux1-dev-Q8_0.gguf", 12708281504,
         "129032f32224bf7138f16e18673d8008ba5f84c1ec74063bf4511a8bb4cf553d"),
        ("flux1-dev-q4", "FLUX.1 dev (Q4)", "diffusion_model", "flux1.dev",
         "flux1-dev-Q4_K_S.gguf", 6805988640,
         "75bb19459b5240c9f373b5af527584af15b675867fa142efadf7478d6abbf62b"),
    )),
    ("city96/FLUX.1-schnell-gguf", "f495746ed9c5efcf4661f53ef05401dceadc17d2", _APACHE, (
        ("flux1-schnell-q8", "FLUX.1 schnell (Q8)", "diffusion_model", "flux1.schnell",
         "flux1-schnell-Q8_0.gguf", 12687821728,
         "f6694941193b10148dbf1f0f498d4ccd3e9875c127fc53946213b68580c66f10"),
        ("flux1-schnell-q4", "FLUX.1 schnell (Q4)", "diffusion_model", "flux1.schnell",
         "flux1-schnell-Q4_K_S.gguf", 6783943712,
         "4fd16477b3a5296d0cf722c4b92a9fd7f30d09ac7495826e4465d8de9c9fd973"),
    )),
    ("QuantStack/FLUX.1-Kontext-dev-GGUF", "2d083027732f81e5548620b57ac47da22d30aa5a", _FLUX1, (
        ("flux1-kontext-q8", "FLUX.1 Kontext dev (Q8)", "diffusion_model", "flux1.kontext",
         "flux1-kontext-dev-Q8_0.gguf", 12714452256,
         "ff2ff71c3755c8ab394398a412252c23382a83138b65190b16e736d457b80f73"),
        ("flux1-kontext-q4", "FLUX.1 Kontext dev (Q4)", "diffusion_model", "flux1.kontext",
         "flux1-kontext-dev-Q4_K_M.gguf", 6931817760,
         "ebd4e92c44c47f104ad64e4353692f37addf06eb99420c9b459334d871c8b750"),
    )),
    ("QuantStack/FLUX.1-Krea-dev-GGUF", "b17b5df266ee23dcdea70e027173002aac36a1c8", _FLUX1, (
        ("flux1-krea-dev-q8", "FLUX.1 Krea dev (Q8)", "diffusion_model", "flux1.krea",
         "flux1-krea-dev-Q8_0.gguf", 12714452256,
         "0d085b1e3ae0b90e5dbf74da049a80a565617de622a147d28ee37a07761fbd90"),
        ("flux1-krea-dev-q4", "FLUX.1 Krea dev (Q4)", "diffusion_model", "flux1.krea",
         "flux1-krea-dev-Q4_K_M.gguf", 6931817760,
         "cf199b88509be2b3476a3372ff03eaaa662cb2b5d3710abf939ebb4838dbdcaf"),
    )),
    ("comfyanonymous/flux_text_encoders", "6af2a98e3f615bdfa612fbd85da93d1ed5f69ef5", _APACHE, (
        ("clip-l", "CLIP-L text encoder", "text_encoder", "clip_l",
         "clip_l.safetensors", 246144152,
         "660c6f5b1abae9dc498ac2d21e1347d2abdb0cf6c0c0c8576cd796491d9a6cdd"),
        ("t5xxl-fp16", "T5-XXL text encoder (fp16)", "text_encoder", "t5xxl",
         "t5xxl_fp16.safetensors", 9787841024,
         "6e480b09fae049a72d2a8c5fbccb8d3e92febeb233bbe9dfe7256958a9167635"),
        ("t5xxl-fp8", "T5-XXL text encoder (fp8)", "text_encoder", "t5xxl",
         "t5xxl_fp8_e4m3fn.safetensors", 4893934904,
         "7d330da4816157540d6bb7838bf63a0f02f573fc48ca4d8de34bb0cbfd514f09"),
    )),
    ("Comfy-Org/Z-Image-Turbo", "6fc90a3b1b653e935a0d175e260736de25b84df5", _APACHE, (
        ("flux1-vae", "FLUX.1 VAE", "vae", "flux1",
         "split_files/vae/ae.safetensors", 335304388,
         "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38"),
        ("zimage-turbo-int8", "Z-Image Turbo (int8)", "diffusion_model", "zimage",
         "split_files/diffusion_models/z_image_turbo_int8_convrot.safetensors", 6201001296,
         "be517ebd47c912a5626a588e1aeea43e6be4a43c0cdcd2b48a2a780d9f358635"),
        ("zimage-turbo-nvfp4", "Z-Image Turbo (nvfp4)", "diffusion_model", "zimage",
         "split_files/diffusion_models/z_image_turbo_nvfp4.safetensors", 4509509600,
         "a553c889dbcb910de4c98293237573219a37007c1074a3f04576646a088bd5c8"),
    )),
    ("Comfy-Org/z_image", "94d47a468ec820d29a5dc09d4642539d76d49542", _APACHE, (
        ("zimage-int8", "Z-Image (int8)", "diffusion_model", "zimage",
         "split_files/diffusion_models/z_image_int8_convrot.safetensors", 6201001296,
         "eb2b470694fbd9778f15efd309000ea0091312c018c10a352c120b1da9bf4279"),
    )),
    ("unsloth/Qwen3-4B-GGUF", "22c9fc8a8c7700b76a1789366280a6a5a1ad1120", _APACHE, (
        ("qwen3-4b-q4", "Qwen3-4B text encoder (Q4)", "text_encoder", "qwen3_4b",
         "Qwen3-4B-UD-Q4_K_XL.gguf", 2546341152,
         "f6e3fb6c2cdc869d16e66c719e94f2c02095d195967230e759a2d77fe814c71f"),
    )),
    ("Comfy-Org/Qwen-Image", "1f12b17be14c89b026c51a91d67c32f84bb047bc", _APACHE, (
        ("qwen-image-2512-fp8", "Qwen-Image 2512 (fp8)", "diffusion_model", "qwen_image",
         "split_files/diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors", 20430679144,
         "5dc80554d5d83390046a2f4a94ece06afb7700bf7b0aaf8bde9769793875876b"),
        ("qwen25vl-7b-fp8", "Qwen2.5-VL-7B text encoder (fp8)", "text_encoder", "qwen25vl_7b",
         "split_files/text_encoders/qwen_2.5_vl_7b_fp8_scaled.safetensors", 9384670680,
         "cb5636d852a0ea6a9075ab1bef496c0db7aef13c02350571e388aea959c5c0b4"),
        ("qwen-image-vae", "Qwen-Image VAE", "vae", "qwen_image",
         "split_files/vae/qwen_image_vae.safetensors", 253806246,
         "a70580f0213e67967ee9c95f05bb400e8fb08307e017a924bf3441223e023d1f"),
    )),
    ("unsloth/Qwen-Image-2512-GGUF", "899597deea5b6e8593a021684b4571e06b59ebea", _APACHE, (
        ("qwen-image-2512-q4", "Qwen-Image 2512 (Q4)", "diffusion_model", "qwen_image",
         "qwen-image-2512-Q4_K_M.gguf", 13299575328,
         "134aa66a4cb27b46e7528486a37d87736a03e48cea6ba88e5de2068543ec6bcc"),
        ("qwen-image-2512-q3", "Qwen-Image 2512 (Q3)", "diffusion_model", "qwen_image",
         "qwen-image-2512-Q3_K_M.gguf", 9012955680,
         "3c9d3d83e0cd5729ef10e75cf1be9168d3565f855881b8697e07eeaf55d4f2d2"),
    )),
    ("unsloth/Qwen-Image-Edit-2511-GGUF", "52838251db242ddd8e8d0118de36c71006d7c397", _APACHE, (
        ("qwen-image-edit-2511-q8", "Qwen-Image-Edit 2511 (Q8)", "diffusion_model", "qwen_image",
         "qwen-image-edit-2511-Q8_0.gguf", 22354590304,
         "0bf71797bf27dac40e3d8c1dc344309cb53f2a08beed6a96120dd77164b3806f"),
        ("qwen-image-edit-2511-q4", "Qwen-Image-Edit 2511 (Q4)", "diffusion_model", "qwen_image",
         "qwen-image-edit-2511-Q4_K_M.gguf", 12842830432,
         "07951f61941a81e236cbd4a9b6f250d49626b3ba518f260135bf2e01a87cf1c8"),
        ("qwen-image-edit-2511-q3", "Qwen-Image-Edit 2511 (Q3)", "diffusion_model", "qwen_image",
         "qwen-image-edit-2511-Q3_K_M.gguf", 9920805472,
         "5631fd3a407880e1fb541dc47696628633c898565136c128d5a2741d4b84e9e9"),
    )),
    # Comfy Tatami: a texture to PBR maps on Qwen-Image-Edit 2509 (the base in int8, five LoRAs, Marigold v2's VAEs and stored prompts).
    ("Comfy-Org/Comfy-Tatami", "d80a590524a01086eb7b2dd6af3bdcbc0a3dd085", _APACHE, (
        ("qwen-image-edit-2509-int8", "Qwen-Image-Edit 2509 (int8)", "diffusion_model", "qwen_image",
         "diffusion_models/qwen_image_edit_2509_int8_convrot.safetensors", 20499083752,
         "638402843782296122f42f2ff557a63a9535c4fbc3f6978308042c8d0f4012b4"),
        ("tatami-basecolor-lora", "Comfy Tatami base colour LoRA", "lora", "qwen_image",
         "loras/comfy_tatami_basecolor.safetensors", 1703764632,
         "fb97e312b490a2e073da00caaa06e5d188870d07ca9525c8b793ffd75b84696b"),
        ("tatami-normal-lora", "Comfy Tatami normal LoRA", "lora", "qwen_image",
         "loras/comfy_tatami_normal.safetensors", 1703764632,
         "abf70eb210157341aa0fb68da64f84e589fa51c8a7b2e23bab519998f5e60a67"),
        ("tatami-height-lora", "Comfy Tatami height LoRA", "lora", "qwen_image",
         "loras/comfy_tatami_height.safetensors", 1703764632,
         "f609663cd0172cd1a3afdaa8298edde8880d8eaad81603a9cf468bc917a3005d"),
        ("tatami-roughness-lora", "Comfy Tatami roughness LoRA", "lora", "qwen_image",
         "loras/comfy_tatami_roughness.safetensors", 1703764632,
         "f77284ce4e47e8c75f8514667d76ff1974cde3435673188e3930834587c0beaa"),
        ("tatami-ao-lora", "Comfy Tatami AO LoRA", "lora", "qwen_image",
         "loras/comfy_tatami_ao.safetensors", 1703764632,
         "42da1fdc5b1a8532a60c9558a0e2276f78362e2576257588ea64e30f27b98b5c"),
        ("marigold-v2-albedo-vae", "Marigold v2 albedo VAE", "vae", "qwen_image",
         "vae/marigold_v2_albedo_vae.safetensors", 253806278,
         "91524d3ecafcbb25ceea3d7a76b09581eb27664fb1ba09996db3da2b1f91563f"),
        ("marigold-v2-depth-vae", "Marigold v2 depth VAE", "vae", "qwen_image",
         "vae/marigold_v2_depth_log_stage2_vae.safetensors", 253806278,
         "0c1a95f7410678a93b59ba42b3a069f50b54ff9f6e35525699eb8fcd63ce332c"),
        ("marigold-v2-normals-vae", "Marigold v2 normals VAE", "vae", "qwen_image",
         "vae/marigold_v2_normals_vae.safetensors", 253806278,
         "66db6213a47b53e8835df48c9977f06cd74c9a973c6f0ac4d65a725de03add71"),
        ("marigold-v2-albedo-conditioning", "Marigold v2 albedo conditioning", "embedding", "qwen_image",
         "embeddings/marigold_v2_albedo_conditioning.safetensors", 2573432,
         "f3d70cc7d4d37743e3f4da197b97a2d2847a8a172a50f86112642ecfa99834fd"),
        ("marigold-v2-depth-conditioning", "Marigold v2 depth conditioning", "embedding", "qwen_image",
         "embeddings/marigold_v2_depth_conditioning.safetensors", 2422904,
         "9f5c00a2df993136c541cdbc37bcfb81ab1ba81adaec25bfb9cbfff81edd7c9c"),
        ("marigold-v2-normals-conditioning", "Marigold v2 normals conditioning", "embedding", "qwen_image",
         "embeddings/marigold_v2_normals_conditioning.safetensors", 2537592,
         "a0f82526b471482dfb2c2403aa63582f7732241d706f1f5b0daeda88762eeb5f"),
    )),
    ("QuantStack/Qwen-Image-Edit-2509-GGUF", "84a3006979126011422eeeefe0c9485ddf431ef5", _APACHE, (
        ("qwen-image-edit-2509-q4", "Qwen-Image-Edit 2509 (Q4)", "diffusion_model", "qwen_image",
         "Qwen-Image-Edit-2509-Q4_K_M.gguf", 13065746976,
         "08f27cdf3e760edef5136ab0afdb9d3ed7a2799bd730b8d5cd9ecb291d808425"),
    )),
    ("Comfy-Org/Qwen-Image-Layered", "02130716aaf54a36f84c9fcfa8a373ab06284e2b", _APACHE, (
        ("qwen-image-layered-fp8", "Qwen-Image-Layered (fp8)", "diffusion_model", "qwen_image.layered",
         "split_files/diffusion_models/qwen_image_layered_fp8mixed.safetensors", 20533591821,
         "e68c406b1bc08c97382a46dce6ed46699bc18a0f50422d97952ee4e8b63ad50a"),
        ("qwen-image-layered-vae", "Qwen-Image-Layered VAE", "vae", "qwen_image.layered",
         "split_files/vae/qwen_image_layered_vae.safetensors", 253816616,
         "c5320595fc61859ccdd0282184208f7b781c983b8ce4c6bc3e7723a807d3d28d"),
    )),
    ("unsloth/Qwen-Image-Layered-GGUF", "4bb0a560b7a8fb190b10498992ea39af5a80ff04", _APACHE, (
        ("qwen-image-layered-q4", "Qwen-Image-Layered (Q4)", "diffusion_model", "qwen_image.layered",
         "qwen-image-layered-Q4_K_M.gguf", 12843358848,
         "6eedc0c9a08f91f1f39959b9ac991d643d351baf45d1248267c4fdd61645dfd0"),
        ("qwen-image-layered-q3", "Qwen-Image-Layered (Q3)", "diffusion_model", "qwen_image.layered",
         "qwen-image-layered-Q3_K_M.gguf", 9013410432,
         "a32683a300661388b8a837f6aa8c432f389946a19110ab10bbee280abfed0987"),
    )),
    ("Comfy-Org/Qwen-Image-2.1", "aacf31a6d48e707f352ecba714cee0680da3479b", _QWEN, (
        ("qwen-image-21-turbo-int8", "Qwen-Image 2.1 Turbo (int8)", "diffusion_model", "qwen_image21",
         "diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors", 7256787829,
         "8144a0182964aa8403ad6dbc011db837304167d235161b9aabaa8532e967314c"),
        ("qwen-image-21-vae", "Qwen-Image 2.1 VAE", "vae", "qwen_image21",
         "vae/qwen_image_2.1_vae_bf16.safetensors", 675509688,
         "bb21f7473051e1ac368515dd3f2e15cd44d7a11748ee8823e1ddca3e4876b7c9"),
    )),
    ("Comfy-Org/Krea-2", "588feaf955b08b9ac4723eeb751752ab045dba71", _KREA2, (
        ("krea2-turbo-fp8", "Krea 2 Turbo (fp8)", "diffusion_model", "krea2",
         "diffusion_models/krea2_turbo_fp8_scaled.safetensors", 13141730784,
         "eb4dd8c612cfd10f64f25b057e6e6bbcb5737c94a7372177e456dbf7579502f1"),
        ("krea2-turbo-nvfp4", "Krea 2 Turbo (nvfp4)", "diffusion_model", "krea2",
         "diffusion_models/krea2_turbo_nvfp4.safetensors", 7673668448,
         "61527003b2d537055494d01bc8efe51d6e86e64192ba23e3721a5647231fe394"),
        ("krea2-raw-int8", "Krea 2 Raw (int8)", "diffusion_model", "krea2",
         "diffusion_models/krea2_raw_int8_convrot.safetensors", 13492686496,
         "5585a4a38c4bcfb6fde2d480a4aa6edf7f665721ebde56d30662c35a45f5fa5c"),
    )),
    ("conradlocke/krea2-identity-edit", "f33b26291c640e8ec50b0da420bfee3c9a660daa", _KREA2EDIT, (
        ("krea2-edit-lora", "Krea 2 edit LoRA", "lora", "krea2",
         "krea2_general_edit_v2_r64.safetensors", 457140008,
         "9d784bd3669388c9ae0069ad42fadac1302740fbab4cfe27b62a5565478a6aa4"),
    )),
    ("circlestone-labs/Anima", "1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101", _ANIMA, (
        ("anima-base", "Anima base", "diffusion_model", "anima",
         "split_files/diffusion_models/anima-base-v1.0.safetensors", 4182218328,
         "bd43b7cffe1ed1153d9c41e7beb2f18cb1273eafbaa3af3edd6a173dc90a006e"),
    )),
    ("circlestone-labs/Anima", "1bb9a04f43992ebb2ad28bcdb79bf14fc6ddf101", _QWEN3_06B, (
        ("qwen3-06b", "Qwen3-0.6B text encoder", "text_encoder", "qwen3_06b",
         "split_files/text_encoders/qwen_3_06b_base.safetensors", 1192135096,
         "cd2a512003e2f9f3cd3c32a9c3573f820bb28c940f73c57b1ddaa983d9223eba"),
    )),
    ("Comfy-Org/MOSS-Image", "2929efe3cdd506c0a430bcfca70a9a8d805cc095", _APACHE, (
        ("moss-image-sft-int8", "MOSS-Image SFT (int8)", "diffusion_model", "moss",
         "diffusion_models/moss_image_sft_int8_convrot.safetensors", 5413698958,
         "b4d1475bc7eeffd7b809e82ea13a1fba1fb85c4e18365af3813722faa5c0fe4f"),
        ("moss-image-edit-lora", "MOSS-Image edit LoRA", "lora", "moss",
         "loras/moss_image_edit_lora_rank_64_bf16.safetensors", 297382216,
         "17a48b8c605dcffdedb92a2b887d18cf316505be90802717669fb6556098dcdf"),
        ("qwen35-9b-w4a8", "Qwen3.5-9B text encoder (4-bit)", "text_encoder", "qwen35_9b",
         "text_encoders/qwen3.5_9b_w4a8_gptq.safetensors", 7343591088,
         "4cc6a1543ad2061806da46f35f90cadb4801dcba246c44782cf42ec0feb6407c"),
    )),
    ("lodestones/Kromoss", "6aa0ae3503a073dc1b23d506a188972cc3cb8972", _APACHE, (
        ("kromoss-int8", "Kromoss (int8)", "diffusion_model", "moss",
         "diffusion_models/kromoss_int8_convrot.safetensors", 5413698958,
         "cacff0dd25cd2cf531e1f5ddae7872c3d57a54dbf66f1a1279f2f118514e7905"),
        ("kromoss-dmd2-lora", "Kromoss 8-step LoRA", "lora", "moss",
         "8-steps-dmd2-lora.safetensors", 1189176800,
         "7683fe1fb51f73f5d690f24dd6b7f46f31ab9a9873729a854ac5c9a420ffe6f2"),
    )),
    ("Comfy-Org/Flux-2-Klein-4B", "5b3abca5c0dc1ecd4eaf3340868d09063fc1c965", _APACHE, (
        ("flux2-vae", "FLUX.2 VAE", "vae", "flux2",
         "split_files/vae/flux2-vae.safetensors", 336211292,
         "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3"),
    )),
    ("ideogram-ai/Ideogram-4.6-dev-Comfy", "d93b2476272e07ca999f8931ed950b7d8691c2ac", _IDEOGRAM46, (
        ("ideogram-4.6-dev-int8", "Ideogram 4.6 dev (int8)", "diffusion_model", "ideogram46",
         "diffusion_models/ideogram_4.6_int8_convrot.safetensors", 9588217306,
         "065b12b2ccd96cf7a79a89d8bb8bd932e7fd756b24ed249c980d1a712042d5af", {"gated": True}),
        ("ideogram-4.6-dev-bf16", "Ideogram 4.6 dev (bf16)", "diffusion_model", "ideogram46",
         "diffusion_models/ideogram_4.6_bf16.safetensors", 18563372656,
         "33efa1039530cd9e1545fd8d169e11c2d68dcac6988f447b2f4be53cf7b30d29", {"gated": True}),
        ("ideogram-4.6-magic-prompt-lora", "Ideogram 4.6 magic prompt LoRA (Qwen3-VL 8B)", "lora", "qwen3vl_8b",
         "loras/qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors", 840052936,
         "6619532aa6cd3ee869a5efeb7f808b35fbdf48c0e96e52bcba24fdcedf2670c0",
         {"gated": True, "needs": ["ideogram-4.6-magic-prompt-system-prompts"]}),
    )),
    # The magic prompt's three system prompts (the release's own text, not shipped with Graft): installed beside the LoRA.
    ("ideogram-ai/Ideogram-4.6-dev", "3293483fef40536b15b2edbb9696ecb870432493", _IDEOGRAM46, (
        ("ideogram-4.6-magic-prompt-system-prompts", "Ideogram 4.6 magic prompt system prompts", "lora", "qwen3vl_8b",
         "magic_prompt_lora/system_prompts.json", 3589,
         "470b1f690dbc569fe71ac3362267ba0eafbe6030bbde608d097586c0eac8fe71", {"gated": True}),
    )),
    ("lvladikov/Ideogram-4.6-dev-Distill-3steps-eDMD-LADD-LoRA", "c1c2179c5ab17d524a30b1e0caccc9001a986402", _IDEOGRAM46, (
        ("ideogram-4.6-edmd-3step-lora", "Ideogram 4.6 dev 3-step LoRA (eDMD)", "lora", "ideogram46",
         "ideogram46_3steps_edmd_ladd_rank_64_lora_comfyui.safetensors", 501413728,
         "57dfebea4014626391d21c9b97158edd33b0f1da8e765bccf70c53f54944ee81"),
    )),
    ("ausboss/Ideogram-4.6-Dev-Outpaint-LoRA", "7eee6039e254ba9fb2556d18899e59a52d6c93b9", _IDEOGRAM46, (
        ("ideogram-4.6-outpaint-lora", "Ideogram 4.6 dev outpaint LoRA", "lora", "ideogram46",
         "ideogram-4.6-dev-outpaint.safetensors", 211734008,
         "8d1905f4553efd680886e977dd8823cbfd59f0dc658da148ab9c17c57544a4a3"),
    )),
    ("Mayradai/ID4.6_Upscale_lora", "77b2282c12e0a1102a1b9784c17119142e34b9a1", _IDEOGRAM46, (
        ("ideogram-4.6-upscale-lora", "Ideogram 4.6 dev upscale LoRA", "lora", "ideogram46",
         "ID4.6_Up_lora.safetensors", 99639576,
         "ef9eb42d86ed5645d36a48113b1fa91ad2be775d247617a22453541e9eb9e374"),
    )),
    # SenseNova U1.6: the ComfyUI single files and step LoRAs, the release's 4-step LoRA under ComfyUI names and its GGUF; each model
    # file fetches the tokenizer folder it reads (installed beside it). The bf16 and GGUF files are declared from their headers.
    ("Comfy-Org/SenseNova-U1", "006a21b7559f2659456772358e2418469886132b", _APACHE, (
        ("sensenova-u1.6-int8", "SenseNova U1.6 8B-MoT (int8)", "diffusion_model", "sensenova_u16",
         "checkpoints/sensenova_u1.6_8b_mot_int8_convrot.safetensors", 17628895236,
         "f6e5dc3bfb2023c3d009a8134b8dea8481551afb21b4a03b0e40ce7c651b6f78", {"needs": ["sensenova-u1.6-tokenizer"]}),
        ("sensenova-u1.6-bf16", "SenseNova U1.6 8B-MoT (bf16)", "diffusion_model", "sensenova_u16",
         "checkpoints/sensenova_u1.6_8b_mot_bf16.safetensors", 35065860024,
         "196861c46c63b1461dfb132ec8010d79ac80fe28e729cc5cceab7a282bb6af88", {"needs": ["sensenova-u1.6-tokenizer"]}),
        ("sensenova-u1.6-8step-lora", "SenseNova U1.6 8-step LoRA", "lora", "sensenova_u16",
         "loras/sensenova_u1.6_8b_mot_8step_lora_bf16.safetensors", 814855596,
         "e37315e45125c53b3aeccaf99a58343409a0b7b344454a8978d29d993bb9b2c5"),
    )),
    ("sensenova/SenseNova-U1.6-8B-MoT-LoRAs", "2b75cdcdc11f7dc5f78058c47c3725ccebe77936", _APACHE, (
        ("sensenova-u1.6-4step-lora", "SenseNova U1.6 4-step LoRA", "lora", "sensenova_u16",
         "SenseNova-U1.6-8B-MoT-LoRA-4step-v1.0-ComfyUI.safetensors", 814855604,
         "edeaf7a2029be3d9f3fd2a84ca32aa8e761eb54eae6f2ea3358693e059db8249"),
    )),
    ("sensenova/SenseNova-U1.6-8B-MoT-GGUF", "2427072366e0ea0688caac703727e02022641ac3", _APACHE, (
        ("sensenova-u1.6-q4", "SenseNova U1.6 8B-MoT (Q4_0)", "diffusion_model", "sensenova_u16",
         "SenseNova-U1.6-8B-MoT-Q4_0.gguf", 12281421216,
         "135ccdde87ebf92f76a6f7a17d604f91df6ba15718f1dd847e0dbb766e8ad28b", {"needs": ["sensenova-u1.6-tokenizer"]}),
    )),
    ("Comfy-Org/MiniMax-H3", "4b53a35191437de05370da548e59aeabe2a5a09a", _H3, (
        ("h3-fl2va-int8", "MiniMax H3 (int8)", "diffusion_model", "h3",
         "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors", 20970379616,
         "e889202c41dafb67b10d67b97f0d8541508036a6090af23425a5c2615d03c47a"),
        ("h3-ref2va-int8", "MiniMax H3 with references (int8)", "diffusion_model", "h3",
         "diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors", 20970379616,
         "9255f52b6677845ad238f20dfaafa94727053694127ab7f255c048f0f9365779"),
        ("h3-text-encoder-int8", "Qwen3-VL-32B text encoder for H3 (int8)", "text_encoder", "qwen3vl_32b_h3",
         "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors", 27141342152,
         "bc2ced0fbea64757fa9acddccfc0b3f4819d1dcf1da6c124d690d368be283923"),
        ("h3-text-encoder-nvfp4", "Qwen3-VL-32B text encoder for H3 (nvfp4)", "text_encoder", "qwen3vl_32b_h3",
         "text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", 15687142551,
         "35a88d51044231fe332301d7a62aa81e3f2cba62febeb446e2c1e3e0ef76f2c6"),
        ("h3-video-vae", "MiniMax H3 video VAE", "vae", "h3",
         "vae/minimax_h3_video_vae_fp16.safetensors", 5207808496,
         "7c1f131492e7eddacaac9069a61b81bdd39de5cc96561e677c5eab1cdce5e522"),
        ("h3-audio-vae", "MiniMax H3 audio VAE", "vae", "h3",
         "vae/minimax_h3_audio_vae_fp32.safetensors", 605254808,
         "8e505d95dd1561d47abd43d4238fd40d9bb1ae9e147ed0a4cba778d76ae4db48"),
    )),
    ("unsloth/MiniMax-H3-GGUF", "babc040eff0084465460ead58fdb8ec44296f8dd", _H3, (
        ("h3-fl2va-q4", "MiniMax H3 (Q4)", "diffusion_model", "h3",
         "minimax_h3_fl2va_pruned-Q4_K.gguf", 11420663904,
         "dd948e08ad0ba3c71bd42f368e283dd82e790f5122a63b276e22a3e0283d0c10"),
        ("h3-fl2va-q3", "MiniMax H3 (Q3)", "diffusion_model", "h3",
         "minimax_h3_fl2va_pruned-Q3_K.gguf", 8759328864,
         "2c3cadbcc87ce2ed550b9be1e3b099198ba31a33a83f051411254c5149f6f59f"),
        ("h3-ref2va-q4", "MiniMax H3 with references (Q4)", "diffusion_model", "h3",
         "minimax_h3_ref2va_pruned-Q4_K.gguf", 11381096544,
         "2fa5840021cf6967843eaeefde9aaa277e540de02986d5ee3d5b0e6a7a8c9dec"),
        ("h3-ref2va-q3", "MiniMax H3 with references (Q3)", "diffusion_model", "h3",
         "minimax_h3_ref2va_pruned-Q3_K.gguf", 8716105824,
         "1e93dbb3b88177c2ea459bcc86bed45c98e60dd39447306ce65680b590045559"),
    )),
    ("Efficient-Large-Model/Open-H3-Regenerate-2K-LoRA", "aa972e8da0c94a73918b48df74bb8da5ec1d9e16", _H3, (
        ("h3-regenerate-2k-lora", "MiniMax H3 Regenerate 2K LoRA", "lora", "h3",
         "open_h3_regenerate_2k_refiner_lora.safetensors", 8301660712,
         "44a24cb8244d6f4aa1748785dcaa6f95c04f38036bd047a41621c155278691a6"),
    )),
    ("Comfy-Org/MiniMax-H3-Image", "bacff39403ac8e4a4cb6e34d5a130455b3da3bf2", _H3IMAGE, (
        ("h3-image-int8", "MiniMax H3-Image (int8)", "diffusion_model", "h3_image",
         "diffusion_models/minimax_h3_image_pruned_int8_convrot.safetensors", 20979314802,
         "83eb140f1ff95c068f8a6886e6d3f3d0d4ab2e07bb2fe6d2ef992a51146ee622"),
        ("h3-image-w4a8", "MiniMax H3-Image (4-bit)", "diffusion_model", "h3_image",
         "diffusion_models/minimax_h3_image_pruned_w4a8.safetensors", 12549794530,
         "517cc19b85348386f4df7c806dce80d839d0899e7cdaa3e1dbb09de964381dbb"),
        ("h3-image-vae", "MiniMax H3-Image VAE", "vae", "h3_image",
         "vae/minimax_h3_image_vae_fp16.safetensors", 1168505312,
         "d80e9c2e5cfc9844869961ff5a58c9a9e52182df6bfb30b26018dd7f348721af"),
    )),
    ("Comfy-Org/Wan-2.1", "d6258323e18f14c60d37899da97ca555f3118259", _APACHE, (
        ("wan21-t2v-1.3b", "Wan 2.1 text to video 1.3B", "diffusion_model", "wan21.t2v1_3b",
         "split_files/diffusion_models/wan2.1_t2v_1.3B_bf16.safetensors", 2838104528,
         "6f999b0d6cb9a72b3d98ac386ed96f57f8cecae13994a69232514ea4974ad5fd"),
        ("wan21-i2v-14b-fp8", "Wan 2.1 image to video 14B, 480p (fp8)", "diffusion_model", "wan21.i2v14b",
         "split_files/diffusion_models/wan2.1_i2v_480p_14B_fp8_scaled.safetensors", 16401356938,
         "b2de21b99b2e72cb0ff15253b07e926f26e7cf1b7e229efc32f94ad1f1ed9395"),
        ("wan21-flf2v-14b-fp8", "Wan 2.1 first and last frame 14B (fp8)", "diffusion_model", "wan21.flf2v14b",
         "split_files/diffusion_models/wan2.1_flf2v_720p_14B_fp8_e4m3fn.safetensors", 16397952536,
         "d68ca694a695274e48e00974128337e06e497d95a1dc09e86fd2a01a405f455f"),
        ("wan21-vace-1.3b", "Wan 2.1 VACE 1.3B", "diffusion_model", "wan21.vace1_3b",
         "split_files/diffusion_models/wan2.1_vace_1.3B_fp16.safetensors", 4309519800,
         "640ccc0577e6a5d4bb15cd91b11b699ef914fc55f126c5a1c544e152130784f2"),
        ("umt5-xxl-fp8", "UMT5-XXL text encoder (fp8)", "text_encoder", "umt5_xxl",
         "split_files/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors", 6735906897,
         "c3355d30191f1f066b26d93fba017ae9809dce6c627dda5f6a66eaa651204f68"),
        ("clip-vision-h", "CLIP ViT-H image encoder", "clip_vision", "vit_h",
         "split_files/clip_vision/clip_vision_h.safetensors", 1264219396,
         "64a7ef761bfccbadbaa3da77366aac4185a6c58fa5de5f589b42a65bcc21f161"),
        ("wan21-vae", "Wan 2.1 VAE", "vae", "qwen_image",
         "split_files/vae/wan_2.1_vae.safetensors", 253815318,
         "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"),
    )),
    ("city96/Wan2.1-I2V-14B-480P-gguf", "b4b6b3b3f0f64975fb33b1d5d1a46ca24e065f03", _APACHE, (
        ("wan21-i2v-14b-q4", "Wan 2.1 image to video 14B, 480p (Q4)", "diffusion_model", "wan21.i2v14b",
         "wan2.1-i2v-14b-480p-Q4_K_M.gguf", 11341184384,
         "d91f7139acadb42ea05cdf97b311e5099f714f11fbe4d90916500e2f53cbba82"),
    )),
    ("city96/Wan2.1-FLF2V-14B-720P-gguf", "0fef557a0a13cbe66000526d2161436e693de93a", _APACHE, (
        ("wan21-flf2v-14b-q4", "Wan 2.1 first and last frame 14B (Q4)", "diffusion_model", "wan21.flf2v14b",
         "wan2.1-flf2v-14b-720p-Q4_K_M.gguf", 11343816128,
         "7652d7d8b0795009ff21ed83d806af762aae8a8faa8640dd07b3a67e4dfab445"),
    )),
    ("Kijai/WanVideo_comfy", "8260d429d19fd7a72304cad059160b95d843913f", _MAGREF, (
        ("wan21-magref-14b-fp8", "MAGREF 14B (fp8)", "diffusion_model", "wan21.magref14b",
         "Wan2_1-Wan-I2V-MAGREF-14B_fp8_e4m3fn.safetensors", 17135435696,
         "b397bd455b6d1cc2c638a6d7fffb4ef51aaa0df67aada564e8a5559f6b5ae79f"),
    )),
    ("Comfy-Org/HuMo", "41dae8144803b33957fa2a675a69f571ef5c952c", _APACHE, (
        ("wan21-humo-17b-fp8", "HuMo 17B (fp8)", "diffusion_model", "wan21.humo17b",
         "split_files/diffusion_models/humo_17B_fp8_e4m3fn.safetensors", 17058372152,
         "222ddeac4dea6b78363cb5be78c47660c92963a69386026cd6dc0de4d3094f66"),
        ("whisper-large-v3", "Whisper large v3 speech encoder", "audio_encoder", "whisper_large",
         "split_files/audio_encoders/whisper_large_v3_fp16.safetensors", 3087130976,
         "a8e94b85976e5864ba3e9525c7e6c83b2a1eca42d4b797a0c7c24d778e40fd95"),
    )),
    ("Comfy-Org/SCAIL-2", "fe3c728bc793ba21ca674688f822afb709ad44fb", _MIT, (
        ("wan21-scail2-int8", "SCAIL-2 14B (int8)", "diffusion_model", "wan21.scail2",
         "diffusion_models/wan2.1_14B_SCAIL_2_int8_convrot.safetensors", 16654506256,
         "a2114c18a811243185f103765cd5004b61652141aa55a9016d3bdceebceb5ac0"),
        ("wan21-scail2-nvfp4", "SCAIL-2 14B (nvfp4)", "diffusion_model", "wan21.scail2",
         "diffusion_models/wan2.1_14B_SCAIL_2_nvfp4_mxpf8_mix.safetensors", 11023570536,
         "5053562142b46a12ef368360373304609ce6e6e010b3fddd35ef1cd27e180e7d"),
    )),
    ("MeiGen-AI/InfiniteTalk", "d59847ebdacf19245bfca3fb23311c0cada8378a", _APACHE, (
        ("wan21-infinitetalk", "InfiniteTalk, one speaker", "model_patch", "wan21.infinitetalk",
         "comfyui/infinitetalk_single.safetensors", 2712714688,
         "11d4871b75bee91f4fe4d5c9f44ff966221b27a3dcb7558e511ac25a2c0e9925"),
    )),
    ("QuantStack/Wan2.2-TI2V-5B-GGUF", "57437632ddd08bdcbd1508c866aa22e126ed51d2", _APACHE, (
        ("wan22-ti2v-5b-q8", "Wan 2.2 TI2V 5B (Q8)", "diffusion_model", "wan22.ti2v5b",
         "Wan2.2-TI2V-5B-Q8_0.gguf", 5400179040,
         "57bece983817ab2f957546683bb670f13be7d99022d45674840cd999a050ea8f"),
    )),
    ("Comfy-Org/Wan-2.2", "5df3a4a3ed0628002308022198249dbbbd045d09", _APACHE, (
        ("wan22-fun-control-5b", "Wan 2.2 Fun Control 5B", "diffusion_model", "wan22.fun_control5b",
         "split_files/diffusion_models/wan2.2_fun_control_5B_bf16.safetensors", 10003303280,
         "ace4718a7c87ee3e5606a68ab79142c4395e81aece76b8120bc886f0fbbe1d16"),
        ("wan22-i2v-high-fp8", "Wan 2.2 image to video 14B, high noise (fp8)", "diffusion_model", "wan21.a14b_i2v",
         "split_files/diffusion_models/wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", 14294742832,
         "6122e79d55e0f235698d11d657f3b196c5273c830da00b2b013c5a048d5e6a42"),
        ("wan22-i2v-low-fp8", "Wan 2.2 image to video 14B, low noise (fp8)", "diffusion_model", "wan21.a14b_i2v",
         "split_files/diffusion_models/wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", 14294742832,
         "5471a457b6ac404202a5fbe6c11595a3d5641fc766b00f38763f72303fffc21e"),
        ("wan22-t2v-high-fp8", "Wan 2.2 text to video 14B, high noise (fp8)", "diffusion_model", "wan21.a14b_t2v",
         "split_files/diffusion_models/wan2.2_t2v_high_noise_14B_fp8_scaled.safetensors", 14293923632,
         "cad711ae211c8b23455ec68cd6a190a33a3d874234a77eb57266d73f8f0e6c9f"),
        ("wan22-t2v-low-fp8", "Wan 2.2 text to video 14B, low noise (fp8)", "diffusion_model", "wan21.a14b_t2v",
         "split_files/diffusion_models/wan2.2_t2v_low_noise_14B_fp8_scaled.safetensors", 14293923632,
         "e71b96d7c82e638694c5e7fb98fac4bfb0e4ddc5fbbb4b1df40da8f0f1278a97"),
        ("wan22-s2v-14b-fp8", "Wan 2.2 speech to video 14B (fp8)", "diffusion_model", "wan21.s2v",
         "split_files/diffusion_models/wan2.2_s2v_14B_fp8_scaled.safetensors", 16394832474,
         "140e75af5534ac3d91e710d9df756f7032addd64b341ba2c1c70e3e6da9aa216"),
        ("wan22-animate-14b-int8", "Wan 2.2 Animate 14B (int8)", "diffusion_model", "wan21.animate",
         "split_files/diffusion_models/wan2.2_animate_14B_int8_convrot.safetensors", 18413068672,
         "419aa0b3d9079a8a39126f2894c3cb2427c288189d2dc8342c61cf0663731cb3"),
        ("wan22-animate-relight-lora", "Wan 2.2 Animate relight LoRA", "lora", "wan21",
         "split_files/loras/wan2.2_animate_14B_relight_lora_bf16.safetensors", 1436673432,
         "5f4b6b9d3bc745a86e7bfd511f3880d90cf59c3bded9584d92c028f583fa74a3"),
        ("wan22-vae", "Wan 2.2 VAE", "vae", "wan22",
         "split_files/vae/wan2.2_vae.safetensors", 1409400960,
         "e40321bd36b9709991dae2530eb4ac303dd168276980d3e9bc4b6e2b75fed156"),
        ("wav2vec2-large", "Wav2Vec2 large speech encoder", "audio_encoder", "wav2vec2_large",
         "split_files/audio_encoders/wav2vec2_large_english_fp16.safetensors", 630997322,
         "f0017a43ea57ef6b3d4866be607844bbd8cada6d30966f7d70044ed0d63d3f9e"),
    )),
    ("QuantStack/Wan2.2-I2V-A14B-GGUF", "6c6717459277b9cd1f72579d78a0fd62a79e57dc", _APACHE, (
        ("wan22-i2v-high-q4", "Wan 2.2 image to video 14B, high noise (Q4)", "diffusion_model", "wan21.a14b_i2v",
         "HighNoise/Wan2.2-I2V-A14B-HighNoise-Q4_K_M.gguf", 9651728896,
         "836250abfaa3411694e2c9cf3a0cc18265329d5156d81aa116d5366b0f8f02e7"),
        ("wan22-i2v-low-q4", "Wan 2.2 image to video 14B, low noise (Q4)", "diffusion_model", "wan21.a14b_i2v",
         "LowNoise/Wan2.2-I2V-A14B-LowNoise-Q4_K_M.gguf", 9651728896,
         "e2f98d834af009d035c6b0918268f2eba0aa8a63025ce942277e2384d40b0866"),
    )),
    ("QuantStack/Wan2.2-T2V-A14B-GGUF", "73eafba53a1a8f29254e4c77f92e74ea27d7cd6f", _APACHE, (
        ("wan22-t2v-high-q4", "Wan 2.2 text to video 14B, high noise (Q4)", "diffusion_model", "wan21.a14b_t2v",
         "HighNoise/Wan2.2-T2V-A14B-HighNoise-Q4_K_M.gguf", 9650090496,
         "e0c490c6e316fd91ff52034e4ca66b825717e33ff11624585c0ccfcb5d410c59"),
        ("wan22-t2v-low-q4", "Wan 2.2 text to video 14B, low noise (Q4)", "diffusion_model", "wan21.a14b_t2v",
         "LowNoise/Wan2.2-T2V-A14B-LowNoise-Q4_K_M.gguf", 9650090496,
         "091a5bae02e14aa016bc9b10a7892efda4c629346b81c5dcebbe30ea2ac8923a"),
    )),
    ("lightx2v/Wan2.2-Distill-Loras", "57adea585d1d21085e2dfc91ce3c7b646cdd9345", _APACHE, (
        ("wan22-i2v-4step-high-lora", "Wan 2.2 image to video 4-step LoRA, high noise", "lora", "wan21",
         "wan2.2_i2v_A14b_high_noise_lora_rank64_lightx2v_4step_1022.safetensors", 634645944,
         "887c3bdeb74e83859c920438e16ca31f39ab18ce189abc5f0e36f8348c5bbb19"),
        ("wan22-i2v-4step-low-lora", "Wan 2.2 image to video 4-step LoRA, low noise", "lora", "wan21",
         "wan2.2_i2v_A14b_low_noise_lora_rank64_lightx2v_4step_1022.safetensors", 739472104,
         "8833bd4fd7c8eabebf0bc8ee5cfaf47f4f310ce116928a02c1adf8941dd4b0f1"),
    )),
    ("Wan-AI/Wan2.2-Animate-14B", "cb93a225fbaf1ca100f54e79da8f994995b689b3", _YOLO10, (
        ("yolov10m", "YOLOv10m person detector", "annotator", "dwpose_det",
         "process_checkpoint/det/yolov10m.onnx", 61659339,
         "89b526498a6d55f869a6ab52e3a2eb20ad45b3711c1f7de3dd9ca0b399dfd6d7"),
    )),
    ("Wan-AI/Wan2.2-Animate-14B", "cb93a225fbaf1ca100f54e79da8f994995b689b3", _APACHE, (
        ("sam2-hiera-large", "Segment Anything 2 large", "sam", None,
         "process_checkpoint/sam2/sam2_hiera_large.pt", 897952466,
         "7442e4e9b732a508f80e141e7c2913437a3610ee0c77381a66658c3a445df87b"),
    )),
    # ViTPose-H whole-body as one graph and one tensor file, which the graph names, so both have to lie in one folder. The release's own
    # export has some 440 loose tensor files.
    ("Kijai/vitpose_comfy", "ae68f4e542151cebec0995b8469c70b07b8c3df4", _VITPOSE, (
        ("vitpose-h-wholebody", "ViTPose-H whole-body pose (ONNX)", "annotator", "dwpose_pose",
         "onnx/vitpose_h_wholebody_model.onnx", 420252,
         "f21466cd6c93d0066782ad5923c14a4e6569133def212dc2895c73596c2e553b", {"needs": ["vitpose-h-wholebody-data"]}),
        ("vitpose-h-wholebody-data", "ViTPose-H whole-body tensors", "annotator", None,
         "onnx/vitpose_h_wholebody_data.bin", 2548958740,
         "f6a9e7cb3a87ed65a098b096029e70150408acfafc3d695019a66b289d7719e1"),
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
    (("wav2vec2-base-chinese", "Wav2Vec2 base speech encoder", "audio_encoder", "wav2vec2_base", False, _MIT,
      "https://huggingface.co/TencentGameMate/chinese-wav2vec2-base/resolve/5f7a6cfdfc5440ec78748f79a9dd66f077c2b463/"), (
        ("chinese-wav2vec2-base.safetensors", "model.safetensors", 380204696,
         "b86f5be7b752fc655c27387a75712f733315a30f976e5875491599615399e773"),
    )),
    (("ideogram-4.6-dmd2-2step-lora", "Ideogram 4.6 dev 2-step LoRA (DMD2)", "lora", "ideogram46", False, _IDEOGRAM46,
      "https://huggingface.co/linoyts/Ideogram-4.6-dev-DMD2-2steps/resolve/71a948e610c03e1945822c07a99b6876291c0327/"), (
        ("ideogram-4.6-dev-dmd2-2steps.safetensors", "pytorch_lora_weights.safetensors", 80249680,
         "be7ea57b8dbdf21ef669451fb28c0fa5a6d41babc2696f4c8c7a9537441da6f4"),
    )),
    # The SenseNova U1.6 tokenizer and config of the release's folder: a single file finds them beside it.
    (("sensenova-u1.6-tokenizer", "SenseNova U1.6 tokenizer", "diffusion_model", None, True, _APACHE,
      "https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT/resolve/e90ed88a9645ce5a416f70c1322103db70377dfe/"), tuple(
        (_f, _f, _size, _sha) for _f, _size, _sha in (
            ("config.json", 2632, "b5c28b643a4cfc771d1303acd12c94126b7a725a6c9796b3d5ecca07e9a582ef"),
            ("vocab.json", 3383407, "87a257b04b17642a0688c98cd1df89c398bda4fee532d6f88b38a659ecb4ac8d"),
            ("merges.txt", 1670344, "455e0caaa06abffc663e9282dfe71dde07fd1991eaf24146bf08793c4dba4497"),
            ("added_tokens.json", 8005, "d0ff3acec259fabfafc1ffa67638aeaf58203e5e604648fb44f072e4efe040c4"),
            ("special_tokens_map.json", 39951, "529306ff26be5cf190b4d96781e63c7dccd03ef0a39f87c0f1289d2d5a67a02f"),
            ("tokenizer_config.json", 63546, "7433b95cec590c7d687259e81bca1bc4630ff39773dbf7f30f7df27a99748077"),
            ("LICENSE", 11357, "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"),
        ))),
    # Unlimited-SVG: the release's folder (its bf16 file with the index, config, tokenizer and processor files, licence); its .py
    # files are not fetched (Graft runs its own port).
    (("unlimited-svg", "Unlimited-SVG (bf16)", "captioner", "unlimited_svg", True, _MIT,
      "https://huggingface.co/baidu/Unlimited-SVG/resolve/63a509cb38ff64917dbc76662bf2fdf4856e47b2/"), tuple(
        (_f, _f, _size, _sha) for _f, _size, _sha in (
            ("model-00001-of-000001.safetensors", 6672547088, "d37b9687838eebfd01cb672ef35257e4aa8cddb3b43418545e4f3499b82f8282"),
            ("model.safetensors.index.json", 257611, "7176cc8c588a0f1e0bd4736f6dc0f507520adf197f0380d13a2aea3e4fcd2695"),
            ("config.json", 2898, "3e2add1fd92fdb163f02be3af1ae9b765f3e1bf3cd018ea0b6fbce9207ca3f7f"),
            ("tokenizer.json", 10350376, "1c48b414abc79b697aeda45882188988393557ac349850e684fa1cd5c47304ad"),
            ("tokenizer_config.json", 760325, "6c0effa3f079bc97fb363e3813c0d272adde38d6c8645a06e0e1d554fef87f94"),
            ("special_tokens_map.json", 801, "ab4bd57ce17d62e39e0a39e739de1e407484f090f0b2c7e391312bca7a5b061a"),
            ("processor_config.json", 460, "0fe7ba9aa6b967a90e4af40d43c8030cbdd3dbcfbb387b8907625d5e54f0dbbe"),
            ("LICENSE", 1060, "574897fbc28338fab9e68c92e2ee17b5a011e0e7dca3dab94974a1db80863c56"),
        ))),
)
# Loxi-Edit: the release's folder layout (its two experts from Hugging Face, the text context from its code repository).
_LOXI_HF = "https://huggingface.co/Soul-AILab/Loxi-Edit/resolve/e1b108f9da487a4a7cc8cf5b11abf4964e7c7825/"
_LOXI_GH = "https://raw.githubusercontent.com/Soul-AILab/Loxi-Edit/94e91ee5edc5d67ac985325dc48250caa17b8c24/"
g.declare_model(id="loxi-edit", title="Loxi-Edit (character replacement, bf16)", kind="diffusion_model", arch="loxi_edit", folder=True,
                license={"name": "apache-2.0", "url": "https://huggingface.co/Soul-AILab/Loxi-Edit", "note": ""},
                files=[{"path": f"{_expert}/{_file}", "url": f"{_LOXI_HF}{_expert}/{_file}", "size": _size, "sha256": _sha}
                       for _expert, _model_sha in (("high_noise_model", "44448b5587802054b9d4e183ac39677591a1e243b25a64d7cb715a6a3c09d416"),
                                                   ("low_noise_model", "4dfdbd832ac4d2eaa2900cd0dc03e42f3a3d8e74d7a11b386b1dec543326203a"))
                       for _file, _size, _sha in (("config.json", 249, "d7aa253f709a0cbf7d005edb9f5b24e6773d3777df47a5c6a2aa8a26e5f9e647"),
                                                  ("diffusion_pytorch_model.safetensors", 2838077328, _model_sha))]
                + [{"path": "replace.npz", "url": f"{_LOXI_GH}replace.npz", "size": 459020,
                    "sha256": "ceb694fb86b7dcca4acf7e97ad4ab75c12fb5a8d03cd923fe3d62045d20da93d"}])

# The annotators of Caption and Tag image: the weights under a name of their own, and the small files of the release in a folder beside them.
_FLORENCE = "https://huggingface.co/microsoft/Florence-2-large/resolve/21a599d414c4d928c9032694c424fb94458e3594/"
_WD = "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3/resolve/b25b82a03f7282e41aa2f257a52c7583b710bd1c/"
_ANNOTATORS = (
    ("florence-2-large", "Florence-2 large (captions, OCR, boxes)", "florence2", {"name": "mit", "url": "https://huggingface.co/microsoft/Florence-2-large"},
     _FLORENCE, 1553563458, "4f38ce741c6b71188fe2b3419a55e11917a8a7b321ae2e63c61da0191b0ebad7", "config", (
         ("config.json", 2445, "6f8a8f92a74ce18b5c1e5646b4a8222477dd1ac49f31b953e75d6fc3e0f8583a"),
         ("generation_config.json", 51, "30e9865458ecc8ee931eeeb43f44f1d169c5ab95be39e0072142a7a6b8f31990"),
         ("preprocessor_config.json", 806, "2f5921bbc53c7cc04251e1027b45b1cec726276be6db23d1bb40641bfbe2cf29"),
         ("tokenizer.json", 1355863, "847bbeab6174d66a88898f729d52fa8d355fafe1bea101cf960dd404581df70e"),
         ("tokenizer_config.json", 34, "79ffcf43af8ebda99d165f61d243180da2e2639952e41e71e11611c18770489c"),
         ("vocab.json", 1099884, "394fdc63c71aabe0a9b97117f5d62fb5fcc4d59b2b3ea929a3929e6a53217b3c"))),
    ("wd-eva02-large-tagger-v3", "WD EVA02 large tagger v3", "wd_tagger",
     {"name": "apache-2.0", "url": "https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3"},
     _WD, 1260796004, "74f05b0aad869d9f91fbc597bc8d157d98abdead573d5c23509a195dbb8a7ef5", "tags", (
         ("selected_tags.csv", 308468, "298633d94d0031d2081c0893f29c82eab7f0df00b08483ba8f29d1e979441217"),)),
)
for _id, _title, _arch, _license, _base, _size, _sha, _beside, _small in _ANNOTATORS:
    g.declare_model(id=_id, title=_title, kind="annotator", arch=_arch, license=_license, needs=[f"{_id}-{_beside}"],
                    files=[{"path": f"{_id}.safetensors", "url": f"{_base}model.safetensors", "size": _size, "sha256": _sha}])
    g.declare_model(id=f"{_id}-{_beside}", title=f"{_title}: its {_beside}", kind="annotator", folder=True, license=_license,
                    files=[{"path": _path, "url": _base + _path, "size": _bytes, "sha256": _hash} for _path, _bytes, _hash in _small])

for (_id, _title, _kind, _arch, _folder, (_name, _url, _note), _base), _files in _LINKS:
    g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, folder=_folder,
                    license={"name": _name, "url": _url or _base.split("/resolve/")[0], "note": _note},
                    files=[{"path": _path, "url": _base + _at, "size": _size, "sha256": _sha} for _path, _at, _size, _sha in _files])
