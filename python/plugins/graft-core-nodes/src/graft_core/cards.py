"""The cards of this pack in the model library (`graft.card_decl`): one for each model a person may look for, with its files as versions.
What else a model needs follows from the card's template. `by_hand` marks a version Graft never recommends by itself: an older one, or one
that does another job.
"""

import graft as g

g.declare_card(
    id="z-image-turbo", title="Z-Image Turbo", maker="Tongyi-MAI", section="pictures", pick=True,
    summary="Photos and pictures with lettering, in 8 steps",
    tags=["photo", "text in pictures", "chinese"], template="zimage-turbo",
    versions=[
        {"label": "int8", "models": ["zimage-turbo-int8"]},
        {"label": "nvfp4", "models": ["zimage-turbo-nvfp4"]},
    ],
)

g.declare_card(
    id="z-image", title="Z-Image Base", maker="Tongyi-MAI", section="pictures",
    summary="Slower than Turbo: more variety, and takes a negative prompt",
    tags=["photo", "negative prompt"], template="zimage-base",
    versions=[
        {"label": "int8", "models": ["zimage-int8"]},
    ],
)

g.declare_card(
    id="flux-1-dev", title="FLUX.1 dev", maker="Black Forest Labs", section="pictures",
    summary="Pictures from long descriptions in plain sentences",
    tags=["photo", "illustration"], template="flux-dev",
    versions=[
        {"label": "Q8", "models": ["flux1-dev-q8"]},
        {"label": "Q4", "models": ["flux1-dev-q4"]},
    ],
)

g.declare_card(
    id="flux-1-schnell", title="FLUX.1 schnell", maker="Black Forest Labs", section="pictures",
    summary="FLUX.1 pictures in four steps",
    tags=["few steps"], template="flux-schnell",
    versions=[
        {"label": "Q8", "models": ["flux1-schnell-q8"]},
        {"label": "Q4", "models": ["flux1-schnell-q4"]},
    ],
)

g.declare_card(
    id="flux-1-krea", title="FLUX.1 Krea dev", maker="Black Forest Labs and Krea", section="pictures",
    summary="FLUX.1 pictures with a focus on photography",
    tags=["photo"], template="flux-krea-dev",
    versions=[
        {"label": "Q8", "models": ["flux1-krea-dev-q8"]},
        {"label": "Q4", "models": ["flux1-krea-dev-q4"]},
    ],
)

g.declare_card(
    id="flux-1-kontext", title="FLUX.1 Kontext dev", maker="Black Forest Labs", section="pictures",
    summary="Edits a picture from a written instruction",
    tags=["edit"], template="flux-kontext-edit",
    versions=[
        {"label": "Q8", "models": ["flux1-kontext-q8"]},
        {"label": "Q4", "models": ["flux1-kontext-q4"]},
    ],
)

g.declare_card(
    id="qwen-image", title="Qwen-Image 2512", maker="Qwen (Alibaba)", section="pictures",
    summary="Posters and pictures with lettering",
    tags=["text in pictures", "poster"], template="qwen-image-text-to-image",
    versions=[
        {"label": "fp8", "models": ["qwen-image-2512-fp8"]},
        {"label": "Q4", "models": ["qwen-image-2512-q4"]},
        {"label": "Q3", "models": ["qwen-image-2512-q3"]},
    ],
)

g.declare_card(
    id="qwen-image-edit", title="Qwen-Image-Edit", maker="Qwen (Alibaba)", section="pictures", pick=True,
    summary="Edits a picture from an instruction and combines up to three",
    tags=["edit", "references", "combine"], template="qwen-image-edit",
    versions=[
        {"label": "2511 Q8", "models": ["qwen-image-edit-2511-q8"]},
        {"label": "2511 Q4", "models": ["qwen-image-edit-2511-q4"]},
        {"label": "2511 Q3", "models": ["qwen-image-edit-2511-q3"]},
        {"label": "2509 int8, older", "models": ["qwen-image-edit-2509-int8"], "by_hand": True},
        {"label": "2509 Q4, older", "models": ["qwen-image-edit-2509-q4"], "by_hand": True},
    ],
)

g.declare_card(
    id="qwen-image-layered", title="Qwen-Image-Layered", maker="Qwen (Alibaba)", section="pictures",
    summary="Splits a picture into transparent layers",
    tags=["layers", "transparent"], template="qwen-image-layered",
    versions=[
        {"label": "fp8", "models": ["qwen-image-layered-fp8"]},
        {"label": "Q4", "models": ["qwen-image-layered-q4"]},
        {"label": "Q3", "models": ["qwen-image-layered-q3"]},
    ],
)

g.declare_card(
    id="qwen-image-2-1", title="Qwen-Image 2.1 Turbo", maker="Qwen (Alibaba)", section="pictures",
    summary="Pictures and edits in 8 steps, transparent background too",
    tags=["edit", "transparent", "few steps"], template="qwen-image-21-text-to-image",
    versions=[
        {"label": "int8", "models": ["qwen-image-21-turbo-int8"]},
    ],
)

g.declare_card(
    id="krea-2-turbo", title="Krea 2 Turbo", maker="Krea", section="pictures", pick=True,
    summary="Photos and pictures in many styles, in 8 steps",
    tags=["photo", "style", "few steps"], template="krea-2-text-to-image",
    versions=[
        {"label": "fp8", "models": ["krea2-turbo-fp8"]},
        {"label": "nvfp4", "models": ["krea2-turbo-nvfp4"]},
    ],
    extras=["krea2-edit-lora"],
)

g.declare_card(
    id="krea-2-raw", title="Krea 2 Raw", maker="Krea", section="pictures",
    summary="The undistilled Krea 2, a base for training; 28 to 52 steps",
    tags=["base model", "training"], template="krea-2-raw-28-steps",
    versions=[
        {"label": "int8", "models": ["krea2-raw-int8"]},
    ],
)

g.declare_card(
    id="anima", title="Anima", maker="CircleStone Labs and Comfy Org", section="pictures", pick=True,
    summary="Anime and illustration, from tags or plain words",
    tags=["anime", "illustration", "tags"], template="anima-text-to-image",
    versions=[
        {"label": "base", "models": ["anima-base"]},
    ],
)

g.declare_card(
    id="moss-image", title="MOSS-Image", maker="OpenMOSS", section="pictures",
    summary="Pictures from words, tags or a layout with boxes",
    tags=["layout", "tags"], template="moss-text-to-image",
    versions=[
        {"label": "SFT int8", "models": ["moss-image-sft-int8"]},
    ],
    extras=["moss-image-edit-lora"],
)

g.declare_card(
    id="kromoss", title="Kromoss", maker="lodestones", section="pictures",
    summary="A MOSS-Image fine-tune that draws in 8 steps",
    tags=["few steps"], template="kromoss-dmd-8-steps",
    versions=[
        {"label": "int8", "models": ["kromoss-int8"]},
    ],
)

g.declare_card(
    id="ideogram-4-6", title="Ideogram 4.6 dev", maker="Ideogram", section="pictures",
    summary="Lettering, logos and layouts; also edits a picture",
    tags=["text in pictures", "logo", "poster", "edit", "layout"], template="ideogram-4.6-text-to-image",
    versions=[
        {"label": "bf16", "models": ["ideogram-4.6-dev-bf16"]},
        {"label": "int8", "models": ["ideogram-4.6-dev-int8"]},
    ],
    extras=["ideogram-4.6-edmd-3step-lora", "ideogram-4.6-dmd2-2step-lora", "ideogram-4.6-outpaint-lora", "ideogram-4.6-upscale-lora",
            "ideogram-4.6-magic-prompt-lora", "ideogram-4.6-magic-prompt-system-prompts"],
)

g.declare_card(
    id="sensenova-u1-6", title="SenseNova U1.6", maker="SenseNova", section="pictures",
    summary="One model that reads, draws and edits pictures",
    tags=["edit", "describe"], template="sensenova-u1.6-text-to-image",
    versions=[
        {"label": "bf16", "models": ["sensenova-u1.6-bf16"]},
        {"label": "int8", "models": ["sensenova-u1.6-int8"]},
        {"label": "Q4", "models": ["sensenova-u1.6-q4"]},
    ],
    extras=["sensenova-u1.6-8step-lora", "sensenova-u1.6-4step-lora"],
)

g.declare_card(
    id="h3-image", title="MiniMax H3-Image", maker="MiniMax", section="pictures",
    summary="Large pictures of 4 megapixels and more, in 6 steps",
    tags=["large", "few steps"], template="h3-image-text-to-image",
    versions=[
        {"label": "int8", "models": ["h3-image-int8"]},
        {"label": "4-bit", "models": ["h3-image-w4a8"]},
    ],
)

g.declare_card(
    id="sdxl", title="SDXL 1.0", maker="Stability AI", section="pictures", pick=True,
    summary="1024 px pictures; the base of many community models and LoRAs",
    tags=["community", "lora", "checkpoint"], template="sdxl-text-to-image",
    versions=[
        {"label": "base", "models": ["sdxl-base"]},
    ],
)

g.declare_card(
    id="sd-1-5", title="Stable Diffusion 1.5", maker="Runway and CompVis", section="pictures",
    summary="Small, for 512 px pictures; many community models build on it",
    tags=["small", "community", "lora", "checkpoint"], template="sd15-text-to-image",
    versions=[
        {"label": "fp16", "models": ["sd15"]},
    ],
)

g.declare_card(
    id="tatami", title="Comfy Tatami materials", maker="Comfy Org", section="pictures",
    summary="Turns a picture of a surface into a full PBR material",
    tags=["material", "texture", "pbr"], template="tatami-image-to-material",
    versions=[
        {"label": "five maps", "models": [
            "tatami-basecolor-lora", "tatami-normal-lora", "tatami-height-lora", "tatami-roughness-lora", "tatami-ao-lora"]},
    ],
)

g.declare_card(
    id="unlimited-svg", title="Unlimited-SVG", maker="Baidu", section="pictures",
    summary="Redraws a picture as an SVG you can edit",
    tags=["vector", "svg", "logo"], template="unlimited-svg-image-to-svg",
    versions=[
        {"label": "bf16", "models": ["unlimited-svg"]},
    ],
)

g.declare_card(
    id="minimax-h3", title="MiniMax H3", maker="MiniMax", section="video", pick=True,
    summary="Video with sound from text, or from a first and last picture",
    tags=["sound", "text to video", "image to video"], template="h3-text-to-video",
    versions=[
        {"label": "int8", "models": ["h3-fl2va-int8"]},
        {"label": "Q4", "models": ["h3-fl2va-q4"]},
        {"label": "Q3", "models": ["h3-fl2va-q3"]},
    ],
    extras=["h3-regenerate-2k-lora"],
)

g.declare_card(
    id="minimax-h3-references", title="MiniMax H3 with references", maker="MiniMax", section="video",
    summary="Keeps the people, places and voices of your references",
    tags=["sound", "references", "character", "voice"], template="h3-reference-to-video",
    versions=[
        {"label": "int8", "models": ["h3-ref2va-int8"]},
        {"label": "Q4", "models": ["h3-ref2va-q4"]},
        {"label": "Q3", "models": ["h3-ref2va-q3"]},
    ],
    extras=["graft.mesh3d/minimax-h3-dmad-4step-lora"],
)

g.declare_card(
    id="wan-2-2-picture", title="Wan 2.2 A14B, from a picture", maker="Wan (Alibaba)", section="video", pick=True,
    summary="Animates a picture in 4 steps with the large Wan 2.2",
    tags=["image to video", "few steps"], template="wan22-image-to-video-a14b-4-step",
    versions=[
        {"label": "fp8", "models": ["wan22-i2v-high-fp8", "wan22-i2v-low-fp8"]},
        {"label": "Q4", "models": ["wan22-i2v-high-q4", "wan22-i2v-low-q4"]},
    ],
)

g.declare_card(
    id="wan-2-2-text", title="Wan 2.2 A14B, from text", maker="Wan (Alibaba)", section="video",
    summary="Clips from a prompt with the large Wan 2.2",
    tags=["text to video"], template="wan22-text-to-video-a14b",
    versions=[
        {"label": "fp8", "models": ["wan22-t2v-high-fp8", "wan22-t2v-low-fp8"]},
        {"label": "Q4", "models": ["wan22-t2v-high-q4", "wan22-t2v-low-q4"]},
    ],
)

g.declare_card(
    id="wan-2-2-5b", title="Wan 2.2 5B", maker="Wan (Alibaba)", section="video",
    summary="704p clips from text or a picture, for cards with less memory",
    tags=["text to video", "image to video", "small"], template="wan22-ti2v-image-to-video",
    versions=[
        {"label": "Q8", "models": ["wan22-ti2v-5b-q8"]},
    ],
)

g.declare_card(
    id="wan-2-2-fun-control", title="Wan 2.2 Fun Control", maker="Alibaba PAI", section="video",
    summary="A new clip that follows the movement of yours",
    tags=["motion", "control", "depth"], template="wan22-fun-control",
    versions=[
        {"label": "5B", "models": ["wan22-fun-control-5b"]},
    ],
)

g.declare_card(
    id="wan-2-2-animate", title="Wan 2.2 Animate", maker="Wan (Alibaba)", section="video",
    summary="Puts a character in the place of a person in a clip",
    tags=["character", "replace", "motion"], template="wan22-animate-replace",
    versions=[
        {"label": "int8", "models": ["wan22-animate-14b-int8"]},
    ],
)

g.declare_card(
    id="wan-2-2-speech", title="Wan 2.2 S2V", maker="Wan (Alibaba)", section="video",
    summary="A picture speaks the words of a recording",
    tags=["speech", "talking", "lip sync"], template="wan22-s2v-speech-to-video",
    versions=[
        {"label": "fp8", "models": ["wan22-s2v-14b-fp8"]},
    ],
)

g.declare_card(
    id="wan-2-1-small", title="Wan 2.1 1.3B", maker="Wan (Alibaba)", section="video",
    summary="480p clips from text with a small model",
    tags=["text to video", "small"], template="wan21-text-to-video",
    versions=[
        {"label": "1.3B", "models": ["wan21-t2v-1.3b"]},
    ],
)

g.declare_card(
    id="wan-2-1-picture", title="Wan 2.1 14B, from a picture", maker="Wan (Alibaba)", section="video",
    summary="Animates a picture at 480p",
    tags=["image to video"], template="wan21-image-to-video",
    versions=[
        {"label": "fp8", "models": ["wan21-i2v-14b-fp8"]},
        {"label": "Q4", "models": ["wan21-i2v-14b-q4"]},
    ],
)

g.declare_card(
    id="wan-2-1-first-last", title="Wan 2.1 first and last frame", maker="Wan (Alibaba)", section="video",
    summary="Fills in the movement between two pictures",
    tags=["first and last frame", "image to video"], template="wan21-first-last-frame",
    versions=[
        {"label": "fp8", "models": ["wan21-flf2v-14b-fp8"]},
        {"label": "Q4", "models": ["wan21-flf2v-14b-q4"]},
    ],
)

g.declare_card(
    id="wan-2-1-vace", title="Wan 2.1 VACE", maker="Wan (Alibaba)", section="video",
    summary="A subject from a picture, the motion from a clip",
    tags=["references", "motion", "control"], template="wan-vace",
    versions=[
        {"label": "1.3B", "models": ["wan21-vace-1.3b"]},
    ],
)

g.declare_card(
    id="magref", title="MAGREF", maker="MAGREF-Video", section="video",
    summary="Keeps several people or things from pictures in one clip",
    tags=["references", "character"], template="wan21-magref-reference-to-video",
    versions=[
        {"label": "fp8", "models": ["wan21-magref-14b-fp8"]},
    ],
)

g.declare_card(
    id="humo", title="HuMo", maker="Tsinghua University and ByteDance", section="video",
    summary="A person from a picture speaks your recording",
    tags=["speech", "talking", "lip sync", "references"], template="wan-humo-text-image-audio-to-video",
    versions=[
        {"label": "17B fp8", "models": ["wan21-humo-17b-fp8"]},
    ],
)

g.declare_card(
    id="scail-2", title="SCAIL-2", maker="Z.ai", section="video",
    summary="A character from a picture moves like the person in a clip",
    tags=["character", "motion", "dance"], template="scail2-animate",
    versions=[
        {"label": "int8", "models": ["wan21-scail2-int8"]},
        {"label": "nvfp4", "models": ["wan21-scail2-nvfp4"]},
    ],
)

g.declare_card(
    id="infinitetalk", title="InfiniteTalk", maker="MeiGen-AI", section="video",
    summary="A picture or a clip speaks your recording",
    tags=["speech", "talking", "lip sync", "dubbing"], template="wan21-infinitetalk-talking-video",
    versions=[
        {"label": "one speaker", "models": ["wan21-infinitetalk"]},
    ],
)

g.declare_card(
    id="loxi-edit", title="Loxi-Edit", maker="Soul AILab", section="video",
    summary="Swaps the person in a clip for another character, in 4 steps",
    tags=["character", "replace", "edit", "few steps"], template="loxi-edit-replace-character",
    versions=[
        {"label": "bf16", "models": ["loxi-edit"]},
    ],
)

g.declare_card(
    id="qwen3-vl", title="Qwen3-VL", maker="Qwen (Alibaba)", section="language",
    summary="Describes pictures and rewrites your prompts",
    tags=["caption", "describe", "prompt"], template="describe-picture",
    versions=[
        {"label": "8B int8", "models": ["qwen3vl-8b-int8"]},
        {"label": "4B int8", "models": ["qwen3vl-4b-int8"]},
    ],
    extras=["florence-2-large", "wd-eva02-large-tagger-v3"],
)

g.declare_card(
    id="dust", title="Dust", maker="Sandflow", section="3d",
    summary="Writes an editable 3D program from a picture or a text",
    tags=["mesh", "text to 3d", "image to 3d"], template="dust-text-to-3d",
    versions=[
        {"label": "9B int8", "models": ["dust-9b-int8"]},
        {"label": "9B 4-bit", "models": ["dust-9b-w4a8"]},
        {"label": "9B bf16", "models": ["dust-9b-bf16"]},
        {"label": "4B int8", "models": ["dust-4b-int8"]},
        {"label": "4B bf16", "models": ["dust-4b-bf16"]},
        {"label": "2B bf16", "models": ["dust-2b-bf16"]},
    ],
)
