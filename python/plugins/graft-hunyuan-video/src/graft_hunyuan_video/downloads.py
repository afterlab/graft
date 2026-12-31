"""Model files Graft offers to download for HunyuanVideo 1.5: the ones the shipped workflows ask for, where one size does not
fit every card in several. Of those that fit an input Graft offers the largest one that fits the card
(`graft models declared` lists them).
"""

import graft as g

# Licence: name, page (empty: the page of the files) and a note, where there is more to say than its sentence in graft.licences.
_HUNYUAN = ("tencent-hunyuan-community", "https://huggingface.co/tencent/HunyuanVideo-1.5", "")

# A repository at a commit, with (id, title, kind, arch, file, size, sha256) of each file and what else its declaration says.
_FILES = (
    ("Comfy-Org/Hunyuan-Video-1.5", "1405a2b738c29b890cf6d03fc038d8d3e92eeed7", _HUNYUAN, (
        ("hunyuan-video15-t2v-480p-fp8", "HunyuanVideo 1.5 text to video, 480p (fp8)", "diffusion_model", "hunyuan_video15",
         "split_files/diffusion_models/hunyuanvideo1.5_480p_t2v_cfg_distilled_fp8_scaled.safetensors", 8330399746,
         "e1dbece6b36d4a3baf7a371e655c127db11233195c5dde44ce0c08831f92b7df"),
        ("hunyuan-video15-i2v-480p-fp8", "HunyuanVideo 1.5 image to video, 480p, few steps (fp8)", "diffusion_model", "hunyuan_video15",
         "split_files/diffusion_models/hunyuanvideo1.5_480p_i2v_step_distilled_fp8_scaled.safetensors", 8335127098,
         "302636263ad01e2659a18b78e96e95f44433b92def7cae1dab29b5105eeb63b1"),
        ("hunyuan-video15-sr-720p-fp8", "HunyuanVideo 1.5 super resolution, 720p (fp8)", "diffusion_model", "hunyuan_video15",
         "split_files/diffusion_models/hunyuanvideo1.5_720p_sr_distilled_fp8_scaled.safetensors", 8335262258,
         "7827c90058bb91d35e6ad2205c22c88682aa7d684fa237ef2260bd5e5c822475"),
        ("hunyuan-video15-upsampler-720p", "HunyuanVideo 1.5 latent upsampler, 720p", "latent_upscaler", "hunyuan_video15",
         "split_files/latent_upscale_models/hunyuanvideo15_latent_upsampler_720p.safetensors", 85854616,
         "9f04d9306f4f2159bd6351f069c0d0e7e0b8c1dc047eb7fd3954f0d357f85203"),
        ("hunyuan-video15-vae", "HunyuanVideo 1.5 VAE", "vae", "hunyuan_video15",
         "split_files/vae/hunyuanvideo15_vae_fp16.safetensors", 2521292758,
         "e7c3091949c27e2d55ae6d5df917b99dadfebbf308e5a50d0ade0d16c90297ae"),
        ("byt5-small-glyph", "ByT5 glyph text encoder", "text_encoder", "byt5_small",
         "split_files/text_encoders/byt5_small_glyphxl_fp16.safetensors", 438643184,
         "516910bb4c9b225370290e40585d1b0e6c8cd3583690f7eec2f7fb593990fb48"),
        ("siglip-so400m-384", "SigLIP image encoder", "clip_vision", "siglip",
         "split_files/clip_vision/sigclip_vision_patch14_384.safetensors", 856505640,
         "1fee501deabac72f0ed17610307d7131e3e9d1e838d0363aa3c2b97a6e03fb33"),
    )),
)
for _repo, _revision, (_name, _url, _note), _rows in _FILES:
    _license = {"name": _name, "url": _url or f"https://huggingface.co/{_repo}", "note": _note}
    for _id, _title, _kind, _arch, _path, _size, _sha, *_more in _rows:
        g.declare_model(id=_id, title=_title, kind=_kind, arch=_arch, license=_license, **dict(*_more),
                        huggingface={"repo": _repo, "revision": _revision, "patterns": [_path]},
                        files=[{"path": _path, "size": _size, "sha256": _sha}])
