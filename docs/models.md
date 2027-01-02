# Models

## The Model library

**Window > Model library** opens a tab with every model Graft has a workflow for, by what you want to make: pictures, video, music and
sound, speech, language, upscaling, masks and control, and 3D. **Model library** in the Models panel, on the start page and under the
list of a model field opens it too. It is there again after a restart, on the page you left.

![The Model library with its first choices](images/model-library.jpg)

- Each card shows a picture made with that model, or a drawing marked **Drawn**. Point at a video card to see it move; press the play button of a sound.
  With reduced motion set, everything stays still.
- **Fits your card** means the version Graft picked goes into your graphics card's memory. The two lists beside the search leave out what is slower on your
  card or not free for every work, and say how many models that hides.
- The search takes words such as "song", "upscale" or a maker's name, and a link to Hugging Face or Civitai.
- The page of a model has its versions (the right one for your card is chosen), what is downloaded and what each file is for, the licence in plain
  words, where it comes from, and what works well with it.

**Try it** gets the files that are missing and then opens the workflow of the picture you saw in a new tab, ready to run. When the licence has limits, or
a token is needed, it asks first. Downloads go on while you work, also with the library closed; the **Downloads** page of the library
shows them. If you have gone on to another workflow when they are done, a message offers to open it.

The arrow keys go from card to card, Enter opens a page, Esc and Alt+Left go back, and Ctrl+F goes to the search. Agents ask for the same list with
`list_model_cards` ([MCP](mcp.md)).

### Installed

**Installed** in the library lists what is on this PC, one line for each model with all its files, and your own files below: what it makes, its size,
when a run last used it, which workflows use it and where it lies.

![Installed: the models on this PC with their size, when a run last used them and which workflows use them](images/installed-models.jpg)

- Search, pick a type, and sort by last use, size or name. A click opens the model's page; that of a file of your own has its picture (one beside the file, or one
  you choose), trigger words, notes and the start values it sets when you pick it.
- **Copies:** Graft reads every file once in the background and then says which ones have the same content, whatever they are called. The reading waits while a
  run goes, and you can stop it and let it go on later.
- **Not used for 30 days** shows what no run used that long. Graft notes the use from version 0.1.5 on, so it says so only after 30 days.
- **Move to trash:** choose lines with their boxes, or take Move to Trash from the "…" menu. The size is shown first, and a part that
  another installed model needs stays. When an open workflow or a run uses a file, Graft asks and names it. The files go to the system's trash with their notes and
  picture; the space is free once you empty it. **Restore** in "In the trash" puts them back where they were, and never over a new file.
- **Some files are only read:** those in a folder that ComfyUI uses too, links, and folders set to read only, as every folder you add is at first. Graft never moves
  or deletes them. For a folder that is yours alone, choose Allow Trash… in Preferences > Models.

With the keyboard: the arrows go from line to line, Space chooses one, Enter opens it, Delete moves it to the trash and Escape goes back.

Every model under [What works](#what-works) was run with a workflow that ships with Graft, and the result was looked at.
Open the workflow from **Templates** in the app, or the file linked here.

**<sup>NC</sup>** marks a licence for non-commercial use, **<sup>R</sup>** one with limits by region or company revenue. The notes are a short
summary, not legal advice: read the licence on the model's page before you use a model for work. Text encoders, VAEs and
LoRAs come with licences of their own.

## What works

### Images

| Model | Workflows to start with | Licence |
|---|---|---|
| [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) | [text to image](../assets/templates/sd15-text-to-image.graft) | CreativeML OpenRAIL-M |
| [SDXL 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0) and checkpoints built on it, also v-prediction ones | [text to image](../assets/templates/sdxl-text-to-image.graft), [v-prediction](../assets/templates/sdxl-vpred.graft) | OpenRAIL++ (each checkpoint names its own) |
| [FLUX.1 schnell](https://huggingface.co/black-forest-labs/FLUX.1-schnell) | [text to image](../assets/templates/flux-schnell.graft), [for small cards](../examples/flux-schnell-fp8-offload.graft) | Apache 2.0 |
| [FLUX.1 dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | [text to image](../assets/templates/flux-dev.graft), [with a speed LoRA](../examples/flux-speed-lora.graft) | FLUX.1 dev licence<sup>NC</sup> |
| [FLUX.1 Krea dev](https://huggingface.co/black-forest-labs/FLUX.1-Krea-dev) | [text to image](../assets/templates/flux-krea-dev.graft) | FLUX.1 dev licence<sup>NC</sup> |
| [FLUX.2 klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) | [text to image](../assets/templates/flux2-klein-text-to-image.graft) | Apache 2.0 |
| [FLUX.2 klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B) | [text to image](../examples/flux2-klein-9b-gguf.graft) | FLUX non-commercial licence<sup>NC</sup> |
| [FLUX.2 dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) | [text to image](../assets/templates/flux2-dev-text-to-image.graft) | FLUX non-commercial licence<sup>NC</sup> |
| [FLUX 3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein) and [Klein Base](https://huggingface.co/black-forest-labs/flux-3-image-klein-base) | [text to image](../assets/templates/flux3-klein-text-to-image.graft), [Base](../examples/flux3-klein-base.graft) | FLUX Kommunity License<sup>NC</sup>; the pictures may be used commercially below 5 million USD yearly revenue |
| [Z-Image Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo) | [text to image](../assets/templates/zimage-turbo.graft) | Apache 2.0 |
| [Qwen-Image 2512](https://huggingface.co/Qwen/Qwen-Image-2512) | [text to image](../assets/templates/qwen-image-text-to-image.graft), [8 steps](../examples/qwen-image-lightning.graft) | Apache 2.0 |
| [Qwen-Image 2.1 and 2.1 Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1) | [Turbo](../assets/templates/qwen-image-21-text-to-image.graft), [2.1 with a Turbo LoRA](../examples/qwen-image-21-turbo-lora.graft) | Qwen Research License<sup>NC</sup> |
| [Ideogram 4.6 dev](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | [text to image](../assets/templates/ideogram-4.6-text-to-image.graft), [2 steps](../examples/ideogram-4.6-2-step-lora.graft), [3 steps](../examples/ideogram-4.6-3-step-lora.graft), [magic prompt](../examples/ideogram-4.6-magic-prompt.graft) | Ideogram 4.6 Non-Commercial License<sup>R</sup>: free to use below 1 million USD yearly revenue, a licence from Ideogram above it, never as a hosted service; [gated](#gated-models) |
| [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo) and [Raw](https://huggingface.co/krea/Krea-2-Raw) | [Turbo](../assets/templates/krea-2-text-to-image.graft), [Raw](../assets/templates/krea-2-raw-text-to-image.graft) | Krea 2 Community License<sup>R</sup>: commercial use below 1 million USD yearly revenue |
| [Anima](https://huggingface.co/circlestone-labs/Anima) | [text to image](../assets/templates/anima-text-to-image.graft), [turbo](../examples/anima-turbo.graft) | CircleStone Labs licence<sup>NC</sup>; the pictures may be used commercially |
| [MOSS-Image SFT](https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT) | [text to image](../assets/templates/moss-text-to-image.graft) | Apache 2.0 |
| [SenseNova U1.6](https://huggingface.co/sensenova/SenseNova-U1.6-8B-MoT) (8B-MoT, one model for text and pictures) | [text to image](../assets/templates/sensenova-u1.6-text-to-image.graft), [8 steps](../examples/sensenova-u1.6-8-step-lora.graft), [4 steps](../examples/sensenova-u1.6-4-step-lora.graft), [self-correction](../examples/sensenova-u1.6-self-correct.graft) | Apache 2.0 |
| [MiniMax H3-Image](https://huggingface.co/MiniMaxAI/MiniMax-H3-Image) | [text to image](../assets/templates/h3-image-text-to-image.graft) | MiniMax H3-Image Community License<sup>R</sup>: not for the EU, the UK, South Korea or the US; permission needed above 1 million USD yearly revenue or to offer it as a service |

### Image editing

| Model | Workflows to start with | Licence |
|---|---|---|
| [FLUX.1 Kontext dev](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev) | [edit a picture](../assets/templates/flux-kontext-edit.graft) | FLUX.1 dev licence<sup>NC</sup> |
| [Qwen-Image-Edit 2511](https://huggingface.co/Qwen/Qwen-Image-Edit-2511) | [edit a picture](../assets/templates/qwen-image-edit.graft), [two pictures](../examples/qwen-image-edit-two-images.graft) | Apache 2.0 |
| [Qwen-Image-Layered](https://huggingface.co/Qwen/Qwen-Image-Layered) | [split a picture into layers](../assets/templates/qwen-image-layered.graft) | Apache 2.0 |
| FLUX.2 klein 4B | [two pictures](../examples/flux2-klein-edit.graft) | as above |
| FLUX 3 Image Klein | [two pictures and a layout box](../examples/flux3-klein-edit.graft) | as above<sup>R</sup> |
| Qwen-Image 2.1 Turbo | [three pictures](../examples/qwen-image-21-edit.graft) | as above<sup>R</sup> |
| Krea 2 Turbo with an edit LoRA | [edit a picture](../assets/templates/krea-2-edit.graft) | as above<sup>R</sup> |
| MOSS-Image SFT with the edit LoRA | [edit a picture](../assets/templates/moss-edit.graft) | as above |
| Ideogram 4.6 dev | [edit a picture](../assets/templates/ideogram-4.6-edit.graft), [outpaint](../examples/ideogram-4.6-outpaint-lora.graft), [restore and upscale](../examples/ideogram-4.6-upscale-lora.graft) | as above<sup>R</sup> |
| MiniMax H3-Image | [edit a picture](../examples/h3-image-edit.graft) | as above<sup>R</sup> |
| SenseNova U1.6 | [edit a picture](../assets/templates/sensenova-u1.6-edit.graft) | as above |

### Video

| Model | Workflows to start with | Licence |
|---|---|---|
| [Wan 2.1 T2V 1.3B](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) | [text to video](../assets/templates/wan21-text-to-video.graft), [video to video](../assets/templates/wan21-video-to-video.graft) | Apache 2.0 |
| [Wan 2.1 I2V 14B](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P) | [image to video](../assets/templates/wan21-image-to-video.graft), [for small cards](../examples/wan21-i2v-14b-streamed.graft) | Apache 2.0 |
| [Wan 2.1 FLF2V 14B](https://huggingface.co/Wan-AI/Wan2.1-FLF2V-14B-720P) | [first and last frame](../assets/templates/wan21-first-last-frame.graft) | Apache 2.0 |
| [Wan 2.2 TI2V 5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | [image to video](../assets/templates/wan22-ti2v-image-to-video.graft) | Apache 2.0 |
| [Wan 2.2 I2V A14B](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B) | [image to video, 4 steps](../assets/templates/wan22-image-to-video-a14b-4-step.graft) | Apache 2.0 |
| [HunyuanVideo 1.5](https://huggingface.co/tencent/HunyuanVideo-1.5) (480p, enlarged to 720p) | [text to video](../assets/templates/hunyuan-video15-text-to-video.graft), [image to video](../assets/templates/hunyuan-video15-image-to-video.graft), [to 720p](../assets/templates/hunyuan-video15-text-to-video-sr.graft), [video to video](../assets/templates/hunyuan-video15-video-to-video.graft) | Tencent Hunyuan Community License<sup>R</sup>: not for the EU, the UK or South Korea |

### Video with sound

| Model | Workflows to start with | Licence |
|---|---|---|
| [LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) (distilled) | [text to video](../assets/templates/ltx-2.5-text-to-video.graft), [image to video](../examples/ltx-2.5-i2v-two-stage.graft), [from a sound](../examples/ltx-2.5-audio-to-video.graft), [sound for a clip](../examples/ltx-2.5-video-to-audio.graft), [control video](../examples/ltx-2.5-ic-lora-control.graft) | LTX-2.x Community License<sup>R</sup>: paid licence from 10 million USD yearly revenue |
| [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) | [text to video](../assets/templates/h3-text-to-video.graft), [first and last frame](../assets/templates/h3-first-last-frame.graft), [from a picture and a voice](../assets/templates/h3-reference-to-video.graft), [continue a clip](../assets/templates/h3-continue-clip.graft) | MiniMax H3 Community License<sup>R</sup>: not for the EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue |
| [SANA-Video 2.5](https://huggingface.co/Efficient-Large-Model/SANA-Video_2.5) (few-step, base) | [text to video](../assets/templates/sana-video-2.5-text-to-video.graft), [4 steps](../examples/sana-video-2.5-4-step.graft), [a 10 s dialogue](../examples/sana-video-2.5-dialogue.graft), [the base model](../examples/sana-video-2.5-base.graft) (not run with the real file) | few-step files: MiniMax H3 Community License<sup>R</sup> (NVIDIA's card says Apache 2.0; the [family page](families/sana-video-2.5.md) names the disagreement); base: Apache 2.0 |

### Guided video

| Model | Workflows to start with | Licence |
|---|---|---|
| [Wan 2.1 VACE 1.3B](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B) | [picture and depth](../examples/wan21-vace-1.3b.graft) | Apache 2.0 |
| [Wan 2.2 VACE Fun A14B](https://huggingface.co/alibaba-pai/Wan2.2-VACE-Fun-A14B) | [picture and pose](../examples/wan22-fun-vace-a14b.graft) | Apache 2.0 |
| [Wan 2.2 Fun Control 5B](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control) | [control video](../assets/templates/wan22-fun-control.graft) | Apache 2.0 |
| [Wan 2.2 Animate 14B](https://huggingface.co/Wan-AI/Wan2.2-Animate-14B) | [move a character](../examples/wan22-animate-14b.graft), [replace a person](../assets/templates/wan22-animate-replace.graft) | Apache 2.0 |
| [SCAIL-2](https://huggingface.co/zai-org/SCAIL-2) | [move a character](../assets/templates/scail2-animate.graft), [long clip](../examples/wan21-scail2-long.graft) | MIT |
| [Loxi-Edit](https://huggingface.co/Soul-AILab/Loxi-Edit) (character replacement, 1.3B) | [replace a person](../assets/templates/loxi-edit-replace-character.graft) | Apache 2.0 |
| [MAGREF 14B](https://huggingface.co/MAGREF-Video/MAGREF) | [from pictures of a person or thing](../assets/templates/wan21-magref-reference-to-video.graft) | Apache 2.0 ([project page](https://github.com/MAGREF-Video/MAGREF)) |

### Talking people

| Model | Workflows to start with | Licence |
|---|---|---|
| [Wan 2.2 S2V 14B](https://huggingface.co/Wan-AI/Wan2.2-S2V-14B) | [picture and speech](../assets/templates/wan22-s2v-speech-to-video.graft) | Apache 2.0 |
| [HuMo 1.7B and 17B](https://huggingface.co/bytedance-research/HuMo) | [1.7B](../examples/wan-humo-1.7b.graft), [17B](../examples/wan-humo-17b.graft) | Apache 2.0 |
| [InfiniteTalk](https://huggingface.co/MeiGen-AI/InfiniteTalk) (one speaker) | [picture and speech](../assets/templates/wan21-infinitetalk-talking-video.graft) | Apache 2.0 |

### Audio

| Model | Workflows to start with | Licence |
|---|---|---|
| [Kokoro v1.0](https://huggingface.co/hexgrad/Kokoro-82M) (82M, English voices) | [speech](../assets/templates/kokoro-speech.graft), [voices and blends](../python/plugins/graft-tts/examples/kokoro-voices.graft) | Apache 2.0 |
| [Chatterbox](https://huggingface.co/ResembleAI/chatterbox), [Chatterbox Turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) and Chatterbox Multilingual (23 languages), with the Perth watermark and its detector | [clone a voice](../assets/templates/chatterbox-clone.graft), [all three models](../python/plugins/graft-tts/examples/chatterbox-clone.graft) | MIT |
| Qwen3-TTS 12Hz: [0.6B Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base), [1.7B CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) and [1.7B VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) | [clone a voice](../assets/templates/qwen3-tts-clone.graft), [all three modes](../python/plugins/graft-tts/examples/qwen3-tts-voices.graft) | Apache 2.0 |
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) (2B, 30 languages, 48 kHz, voice design, cloning with style, cloning from a clip with its transcript) | [voice design](../assets/templates/voxcpm2-voice-design.graft), [clone with style and with the transcript](../python/plugins/graft-tts/examples/voxcpm2-clone.graft) | Apache 2.0 |
| [OmniVoice](https://huggingface.co/k2-fsa/OmniVoice) (0.6B, 600+ languages, 24 kHz, voice design, cloning from a clip with its transcript, laughter and pronunciation marks in the text) | [clone a voice](../assets/templates/omnivoice-clone.graft), [one sentence in four scripts](../python/plugins/graft-tts/examples/omnivoice-languages.graft) | CC-BY-NC 4.0 weights<sup>NC</sup>; the audio tokenizer in the download is under Boson's Higgs Audio 2 Community License (Llama 3 based: attribution, a limit of 100,000 annual active users, no use to improve other language models) |
| [Whisper large-v3 turbo](https://huggingface.co/openai/whisper-large-v3-turbo) (speech to text, word timestamps) | [subtitles](../assets/templates/whisper-subtitles.graft) | MIT |
| [Cohere Transcribe 2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and [Nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano) (speech to text in 14 languages, word timestamps, text alignment) | [subtitles](../assets/templates/cohere-transcribe-subtitles.graft), [lyrics timing](../python/plugins/graft-tts/examples/cohere-align-lyrics.graft) | Apache 2.0 |
| [ACE-Step 1.5](https://huggingface.co/ACE-Music/Ace-Step1.5) (turbo and base, 5 Hz language model) | [a song](../assets/templates/ace-step-song.graft), [repaint and extract](../python/plugins/graft-music/examples/ace-step-text2music-repaint-extract.graft) | MIT |
| [ACE Music V1 Flash](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash) | [a streamed song](../assets/templates/ace-flash-song.graft), [with a score check](../python/plugins/graft-music/examples/ace-flash-streamed-song.graft) | ACE Music v1 Flash Community License<sup>R</sup>: the name "ACE Music" linked in a product; a written licence for a music service or above 500,000 USD yearly revenue |
| [Stable Audio 3](https://huggingface.co/Comfy-Org/stable-audio-3) (small music, small sfx and medium, distilled) | [music](../assets/templates/stable-audio-3-music.graft), [music, inpaint, variation, continuation and sound effect](../python/plugins/graft-music/examples/stable-audio-3-proof.graft) | Stability AI community licence<sup>R</sup>: read it before you use the music for work |
| [MOSS-SoundEffect v2.0](https://huggingface.co/OpenMOSS-Team/MOSS-SoundEffect-v2.0) (sound effects and ambience from English or Chinese text, up to 30 s, 48 kHz) | [a sound effect](../assets/templates/moss-sound-effect.graft), [a Chinese prompt and a 30 s ambience](../python/plugins/graft-music/examples/moss-sfx-chinese-and-ambience.graft) | Apache 2.0 |
| [MiniMax Music 3](https://huggingface.co/MiniMaxAI/MiniMax-Music3) (44.1 kHz stereo) | [a song](../assets/templates/minimax-music3-song.graft) | MiniMax-Music3 Community License<sup>R</sup>: "MiniMax-Music3" shown in a commercial product; written permission above 20 million USD yearly revenue |
| [YuE2](https://huggingface.co/m-a-p/YuE2-3B) | [a song from lyrics, with an ABC score](../assets/templates/yue2-song.graft) | CC BY-NC 4.0<sup>NC</sup> |
| Stem separation: BS-RoFormer (ep 317), Mel-Band RoFormer ([safetensors copy](https://huggingface.co/Kijai/MelBandRoFormer_comfy)) and [Demucs](https://github.com/facebookresearch/demucs) htdemucs, htdemucs_ft and htdemucs_6s | [vocals](../assets/templates/stems-vocals.graft), [karaoke](../assets/templates/stems-demucs-karaoke.graft) | MIT for Demucs and Mel-Band RoFormer; the BS-RoFormer file states none |
| [MMAudio](https://huggingface.co/hkchengrex/MMAudio) (sound for a video: small 16 kHz and large 44.1 kHz) | [sound for a video](../assets/templates/mmaudio-sound-for-video.graft) | CC BY-NC 4.0<sup>NC</sup>; its CLIP file (Apple DFN5B) is for research only |

### 3D

Each mesh template starts from an ordinary photo of one object: BiRefNet cuts the object out first. The result is a GLB file that
opens in [Outputs](window.md#outputs), where you can turn it. Apple Sharp's template turns a whole photo, background included, into
a [Gaussian splat](gaussian-splats.md) that opens in the splat viewer; Apple FLiTo makes a splat or a GLB of the cut-out object;
[splat training](families/splat-training.md) fits a splat to the frames of a video that circles a subject. On a 24 GB card the
TRELLIS.2 template took 14 seconds, the Pixal3D one 23 and the Hunyuan3D one 68; TRELLIS.2 also ran with the card limited to 8 GB
([times and memory](#times-and-memory)).

| Model | Workflows to start with | Licence |
|---|---|---|
| [TRELLIS.2](https://huggingface.co/microsoft/TRELLIS.2-4B) | [photo to 3D](../assets/templates/trellis2-image-to-3d.graft), [finer, at 1024](../python/plugins/graft-3d/examples/trellis2-image-to-glb-1024.graft) | MIT; its image encoder DINOv3 has Meta's [DINOv3 License](https://huggingface.co/camenduru/dinov3-vitl16-pretrain-lvd1689m/blob/main/LICENSE.md) |
| [Pixal3D](https://huggingface.co/TencentARC/Pixal3D) | [photo to 3D](../assets/templates/pixal3d-image-to-3d.graft), [from four views](../python/plugins/graft-3d/examples/pixal3d-multiview-1024.graft) | MIT; DINOv3 as above |
| [Direct3D-V3](https://huggingface.co/Comfy-Org/Direct3D-v3) (refines a coarse mesh with a picture) | [photo to detailed 3D](../assets/templates/direct3d-v3-image-to-3d.graft), [from a clay render](../python/plugins/graft-3d/examples/direct3d-v3-clay-render.graft) | MIT; DINOv3 as above; the clay-render example uses Qwen-Image 2.1 Turbo (Qwen Research License<sup>NC</sup>) |
| [Hunyuan3D 2.1](https://huggingface.co/tencent/Hunyuan3D-2.1) (shape and textures) | [photo to 3D](../assets/templates/hunyuan3d-image-to-3d.graft), [the shape alone](../python/plugins/graft-3d/examples/hunyuan3d-shape.graft) | Tencent Hunyuan 3D 2.1 Community License<sup>R</sup>: not for the EU, the UK or South Korea; permission needed above 1 million monthly users; its output may not be used to improve other AI models |
| [Apple Sharp](https://huggingface.co/apple/Sharp) (a photo to a 3D Gaussian splat in metres) | [photo to 3D splat](../assets/templates/sharp-image-to-splat.graft), [the release's camera move](../python/plugins/graft-3d/examples/sharp-camera-move.graft) | Apple Machine Learning Research Model License<sup>NC</sup>: research only, outputs included |
| [Apple FLiTo](https://huggingface.co/OzzyGT/flito_1step_diffusers) (a photo to a 3D Gaussian splat or a coloured 3D model in one step) | [photo to 3D splat](../assets/templates/flito-image-to-splat.graft), [photo to 3D model](../assets/templates/flito-image-to-mesh.graft), [a cut-out PNG to both](../python/plugins/graft-3d/examples/flito-cut-out-png.graft) | Apple Machine Learning Research Model License<sup>NC</sup>: research only, outputs included; DINOv2 Apache-2.0 |
| Splat training with [Depth Anything 3](https://huggingface.co/depth-anything/DA3-LARGE-1.1) cameras (an orbit video to a 3D Gaussian splat) | [an orbit video to a splat](../assets/templates/splat-orbit-video-to-splat.graft), [camera guides and reference views](../assets/templates/splat-camera-guides.graft), [polish on camera rings](../python/plugins/graft-3d/examples/splat-polish-from-rings.graft) | DA3-LARGE-1.1: its model card names Apache-2.0, its authors' GitHub table CC BY-NC 4.0, so commercial use is not settled; the training itself needs no weights |
| [H3 Image to Splat](https://github.com/tazmannner/H3-Image-to-Splat) (one picture to a full-sphere 3D Gaussian splat, on MiniMax H3-Image, MiniMax H3, RelayVSR x2, BiRefNet and Depth Anything 3) | [a base splat from one picture](../assets/templates/h3-image-to-splat.graft), [polish on redrawn rings](../assets/templates/h3-splat-polish.graft), [both in one click](../assets/templates/h3-image-to-splat-one-click.graft) | MiniMax H3 and H3-Image Community Licenses<sup>R</sup>: not for the EU, the UK, South Korea or the US; permission needed above 1 million USD yearly revenue (H3-Image) or 20 million (H3); the DMAD 4-step LoRA states no licence and is made from MiniMax H3; Real-ESRGAN x2plus BSD-3-Clause; Depth Anything 3 Large 1.1: Apache-2.0 on its model card, CC BY-NC 4.0 in its authors' GitHub table, so commercial use is not settled; the workflows MIT |
| [Sand3D](https://github.com/Sandflow-ai/sand3d) (3D models and jointed objects from programs; no weights) | [program to 3D model](../assets/templates/sand3d-program.graft), [from Sandflow's datasets](../python/plugins/graft-sand3d/examples/sand3d-articraft-yaw-module.graft) | Sand3D Apache-2.0; it runs on bpy (Blender as a Python module), **GPL-3.0**, downloaded only for Sand3D after a question; the dataset programs CC BY 4.0, credit Sandflow |
| [Dust](https://huggingface.co/Sandflow/dust-research-v1-9b) (Sandflow: a photo, four views or a text to an editable Sand3D program, run in Sand3D) | [photo to 3D program](../assets/templates/dust-image-to-3d.graft), [four views](../assets/templates/dust-views-to-3d.graft), [text](../assets/templates/dust-text-to-3d.graft) | CC BY-NC 4.0<sup>NC</sup>, not gated; its programs run on bpy (GPL-3.0) in Sand3D's environment, downloaded after a question |

#### Even quads or triangles (remeshing)

The meshes of these models are hundreds of thousands of uneven triangles. **Remesh (Instant Meshes)** makes a new, light mesh of
the same shape from quads or triangles of one size that follow its features: better to edit, sculpt or animate. It needs no model
file, no graphics card and no Python.

1. Wire the `mesh` of any 3D node into it, or pick a GLB, glTF, OBJ or PLY file. Doubled vertices, broken faces, edges
   with too many faces and loose specks are taken care of; each piece is remeshed on its own.
2. Choose **Faces**: `quads` (nothing else), `quad-dominant` (a few triangles and pentagons, closer to even squares) or `triangles`.
3. Set the size: **Count** in vertices or faces, or an **Edge length**. With 0 it makes a sixteenth of the vertices.
4. For machines, furniture and other hard surfaces set **Crease angle** to about 30, so edges stay sharp. For an open sheet turn on
   **Align to boundaries**.

It saves a GLB and an OBJ (turn **Save** off when the mesh only goes on to another node). You see the result on the node and in Outputs, where the
wireframe draws the quads. The OBJ keeps quads as quads for modelling programs; so
does Save mesh with the format `obj`. The GLB holds triangles, as every GLB does, with a mark that Blender's glTF add-on and Graft read to
put the quads together again.

The new mesh has no UVs, so it cannot keep a texture. **Carry colours** puts the texture's base colour on the vertices instead: the more vertices,
the finer the picture. A mesh that is open inside, as those of TRELLIS.2 are, keeps open edges. Very thin parts can lose detail or get small holes at a low count; ask for more faces then. Turn on
**Deterministic** (under Advanced) when the same input must give the very same mesh again, on any computer.

### Restoration

| Model | Workflows to start with | Licence |
|---|---|---|
| SeedVR2 [3B](https://huggingface.co/ByteDance-Seed/SeedVR2-3B) and [7B](https://huggingface.co/ByteDance-Seed/SeedVR2-7B) (pictures and video) | [a picture](../assets/templates/seedvr2-upscale.graft), [a clip](../python/plugins/graft-restore/examples/seedvr2-upscale-video.graft) | Apache 2.0 |
| [RelayVSR](https://huggingface.co/kopper/RelayVSR) (video, 4x) and [its 2x model](https://huggingface.co/lightx2v/RelayVSR_X2) | [a clip](../assets/templates/relayvsr-video-upscale.graft) | Apache 2.0 |
| Kandinsky ImageSR [2.0 Flash](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0-Flash) and [2.0](https://huggingface.co/kandinskylab/Kandinsky-ImageSR-2.0) (pictures, x1, x2, x4) | [a picture](../assets/templates/kandinsky-imagesr-upscale.graft), [2.0 beside bicubic](../python/plugins/graft-restore/examples/kandinsky-imagesr-upscale-2.0.graft) | MIT |
| [Kandinsky 6.0 VSR 2.0](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) (video, x2, x2.25, x4) | [a clip](../assets/templates/kandinsky-vsr-video-upscale.graft), [4x](../python/plugins/graft-restore/examples/kandinsky-vsr-upscale-video-x4.graft) | MIT |
| [TaoMate-RefVSR](https://huggingface.co/TaoLiveAIGC/TaoMate-RefVSR) (video, x2, x3, x4, guided by a prompt, reference pictures and an HD opening frame; runs on MiniMax H3 Ref2VA) | [a clip](../assets/templates/taomate-refvsr-upscale.graft) (2x; 4x was not run), [3x with two pictures](../python/plugins/graft-restore/examples/taomate-refvsr-x3-two-references.graft) | MiniMax H3 Community License<sup>R</sup> and the release's notice<sup>NC</sup>: not for the EU, the UK, South Korea or the US; permission needed above 20 million USD yearly revenue; academic research and demonstration only, no commercial use |
| [ObsSplat](https://huggingface.co/LatrixLabs/obs-splat) (video, x2 to x8, and frames between frames, x1 to x8) | [a clip](../assets/templates/obssplat-upscale-video.graft), [a GoPro clip 8x](../python/plugins/graft-restore/examples/obssplat-upscale-video-x8.graft) | Apache 2.0 |
| [Overtone](https://huggingface.co/mrfakename/overtone) (audio: compressed or band-limited sound back to 48 kHz stereo; base and small) | [a song or a recording](../assets/templates/overtone-restore-audio.graft), [the sound of a video](../python/plugins/graft-restore/examples/overtone-restore-video-sound.graft) | Apache 2.0 |
| [GFPGAN v1.4](https://github.com/TencentARC/GFPGAN) (faces) | [a photo](../assets/templates/face-restore.graft) | Apache 2.0 |
| [RestoreFormer++](https://github.com/wzhouxiff/RestoreFormerPlusPlus) (faces) | [a photo](../assets/templates/face-restore.graft) (pick it as the face model), [beside GFPGAN](../python/plugins/graft-restore/examples/sdxl-face-restore.graft) | Apache 2.0 |

The checks listed under [Known limits](#known-limits) apply. Models of these families that ran only as far as loading their files,
such as the ACE-Step 1.5 XL models, the Stable Audio 3 base models and the other Qwen3-TTS sizes, are on their
[family page](families/) but not in this list.

### Helpers

| What | Files | Workflows to start with |
|---|---|---|
| ControlNet | SD 1.5 (v1.1 set), SDXL Union ProMax, Fun ControlNet Union for Z-Image Turbo, Qwen-Image 2512, Qwen-Image 2.1, FLUX.2 dev and MiniMax H3, LLLite depth for Anima | [SD 1.5](../assets/templates/sd15-controlnet.graft), [Z-Image](../examples/zimage-turbo-fun-controlnet.graft), [Qwen-Image](../examples/qwen-image-fun-controlnet.graft), [Qwen-Image 2.1](../examples/qwen-image-21-fun-controlnet.graft), [FLUX.2 dev](../examples/flux2-dev-fun-controlnet.graft), [MiniMax H3](../examples/h3-fun-controlnet.graft), [Anima](../examples/anima-lllite.graft) |
| Pictures as a guide | IP-Adapter for SD 1.5, FLUX.1 Redux<sup>NC</sup> | [Redux](../examples/flux-redux-variation.graft) |
| Keep a face | InstantID for SDXL, PuLID for SDXL and FLUX.1 dev<sup>NC</sup> (the InsightFace face models they need are for non-commercial research) | [InstantID](../examples/sdxl-instantid.graft), [PuLID SDXL](../examples/sdxl-pulid.graft), [PuLID FLUX](../examples/flux-pulid.graft) |
| Select and cut out | SAM 3, BiRefNet, ultralytics detectors | [select by name](../examples/sam3-segment.graft), [follow in a clip](../examples/sam3-track-video.graft), [remove a background](../examples/birefnet-remove-background.graft) |
| Upscale and repair | upscale models such as RealESRGAN, face detailer | [upscale](../assets/templates/recipe-upscale.graft), [face fix](../assets/templates/recipe-face-fix.graft) |
| Clean up footage and photos | none: deinterlace, denoise, deflicker, stabilise, crop black bars, straighten a page or a building | [clean up a clip](../python/plugins/graft-restore/examples/video-cleanup.graft), [straighten](../python/plugins/graft-restore/examples/perspective-correct.graft) |
| Merge and bake | two checkpoints of one family, LoRAs | [merge two and bake a LoRA](../examples/model-merge.graft) |
| Smoother video | RIFE, FILM | [interpolate](../python/plugins/graft-media/examples/video-interpolate.graft) |
| Captions and prompts | Florence-2, WD tagger, Qwen language and vision models | [describe and tag](../examples/image-captions.graft) |
| Picture or text to PBR material | [Comfy Tatami](https://huggingface.co/Comfy-Org/Comfy-Tatami) (Apache 2.0, not gated): base colour, normal, height, roughness and AO from one picture of a surface; the text template draws the texture with MiniMax H3-Image<sup>R</sup> (licence as above) | [picture to material](../assets/templates/tatami-image-to-material.graft), [text to material](../assets/templates/tatami-text-to-material.graft) |
| Picture to editable SVG | [Unlimited-SVG](https://huggingface.co/baidu/Unlimited-SVG) (MIT, not gated): drawings, diagrams, charts and photos redrawn as SVG code | [picture to SVG](../assets/templates/unlimited-svg-image-to-svg.graft) |

## Times and memory

Before 0.1.0 the shipped workflows ran on one computer with a 24 GB card, with the settings they ship with. One main workflow per
model is listed here; the [family pages](families/) have the others and say which files ran.

| Workflow | Result | Time (sampling) | Memory | Card limited to 12 GB | Card limited to 8 GB |
|---|---|---|---|---|---|
| [SD 1.5 hires fix](../assets/templates/sd15-hires-fix.graft) | 768x768 | 3.2 s (1.5 s) | – | – | 4.3 s |
| [SDXL hires fix](../assets/templates/sdxl-hires-fix.graft) | 1536x1536 | 12 s (8.7 s) | 13.2 GB | 19 s, 7.8 GB | 12 s, 7.0 GB |
| [FLUX.1 dev text to image](../assets/templates/flux-dev.graft) | 1024x1024 | 25 s (15 s)\* | 14.5 GB | 26 s, 8.3 GB\* | 23 s, 5.8 GB\* |
| [FLUX.2 klein text to image](../assets/templates/flux2-klein-text-to-image.graft) | 1024x1024 | 3.2 s (1.2 s)\* | – | 6.3 s, 8.6 GB\* | 7.5 s, 6.0 GB\* |
| [FLUX.2 dev text to image](../assets/templates/flux2-dev-text-to-image.graft) | 1024x1024 | 177 s (164 s)\* | 16.8 GB | 200 s, 9.8 GB\* | – |
| [FLUX 3 Image Klein text to image](../assets/templates/flux3-klein-text-to-image.graft) | 1024x1024 | 14 s (8.1 s)\* | 6.8 GB | 14 s, 4.7 GB\* | 15 s, 6.8 GB\* |
| [Z-Image Turbo text to image](../assets/templates/zimage-turbo.graft) | 1024x1024 | 7.4 s (5.7 s)\* | 7.2 GB | 13 s, 9.2 GB\* | 7.5 s, 6.0 GB\* |
| [Qwen-Image text to image](../assets/templates/qwen-image-text-to-image.graft) | 1328x1328 | 146 s (140 s)\* | 14.4 GB | 153 s, 11.4 GB\* | – |
| [Qwen-Image 2.1 text to image](../assets/templates/qwen-image-21-text-to-image.graft) | 1024x1024 | 7.4 s (5.4 s)\* | 8.6 GB | 12 s, 11.7 GB\* | 12 s, 6.3 GB\* |
| [Krea 2 Turbo text to image](../assets/templates/krea-2-text-to-image.graft) | 1024x1024 | 12 s (8.7 s)\* | 14.4 GB | 19 s, 11.2 GB\* | 11 s, 7.6 GB\* |
| [Anima text to image](../assets/templates/anima-text-to-image.graft) | 1024x1024 | 19 s (9.2 s) | 5.8 GB | – | 19 s, 5.8 GB |
| [MOSS-Image text to image](../assets/templates/moss-text-to-image.graft) | 1024x1024 | 66 s (63 s)\* | 8.4 GB | 67 s, 6.9 GB\* | 66 s, 7.4 GB\* |
| [MiniMax H3-Image text to image](../assets/templates/h3-image-text-to-image.graft) | 2048x2048 | 25 s (17 s)\* | 13.9 GB | 27 s, 11.0 GB\* | – |
| [FLUX.1 Kontext dev edit a picture](../assets/templates/flux-kontext-edit.graft) | 1024x1024 | 58 s (48 s)\* | 9.9 GB | – | – |
| [Qwen-Image-Edit edit a picture](../assets/templates/qwen-image-edit.graft) | 1024x1024 | 153 s (141 s) | 15.0 GB | – | – |
| [Qwen-Image-Layered split a picture into layers](../assets/templates/qwen-image-layered.graft) | 640x640 | 228 s (199 s)\* | 15.0 GB | – | – |
| [Wan 2.1 text to video](../assets/templates/wan21-text-to-video.graft) | 832x480, 33 frames | 39 s (31 s)\* | 8.1 GB | 38 s, 4.3 GB\* | 39 s, 5.6 GB\* |
| [Wan 2.2 TI2V 5B image to video](../assets/templates/wan22-ti2v-image-to-video.graft) | 1280x704, 81 frames | 134 s (116 s)\* | 19.4 GB | 143 s, 11.4 GB, 40 dB\* | – |
| [Wan 2.2 A14B image to video, 4 steps](../assets/templates/wan22-image-to-video-a14b-4-step.graft) | 832x480, 81 frames | 79 s (63 s)\* | 18.3 GB | 76 s, 11.9 GB, 40 dB\* | – |
| [HunyuanVideo 1.5 text to video](../assets/templates/hunyuan-video15-text-to-video.graft) | 848x480, 49 frames | 154 s (138 s)\* | 17.2 GB | 158 s, 10.8 GB\* | – |
| [LTX-2.5 text to video with sound](../assets/templates/ltx-2.5-text-to-video.graft) | 768x512, 121 frames | 34 s (20 s)\* | 15.6 GB | 31 s, 11.2 GB, 35 dB\* | – |
| [MiniMax H3 text to video with sound](../assets/templates/h3-text-to-video.graft) | 640x384, 124 frames | 90 s (81 s)\* | 17.7 GB | 94 s, 9.2 GB\* | – |
| [Wan 2.2 Fun Control video to video](../assets/templates/wan22-fun-control.graft) | 1280x704, 81 frames | 234 s (209 s)\* | 14.1 GB | – | – |
| [Wan 2.2 Animate replace a character](../assets/templates/wan22-animate-replace.graft) | 832x480, 77 frames | 404 s (364 s)\* | 19.4 GB | – | – |
| [Wan 2.2 S2V picture and speech to video](../assets/templates/wan22-s2v-speech-to-video.graft) | 832x480, 77 frames | 19 min (18 min)\* | 20.8 GB | – | – |
| [TRELLIS.2 photo to textured 3D model](../assets/templates/trellis2-image-to-3d.graft) | GLB | 13 s (4.6 s) | 12.4 GB | 13 s, 9.9 GB | 19 s, 5.9 GB |
| [Hunyuan3D 2.1 photo to textured 3D model](../assets/templates/hunyuan3d-image-to-3d.graft) | GLB | 62 s (26 s) | 16.3 GB | 62 s, 8.0 GB | – |
| [Pixal3D photo to textured 3D model](../assets/templates/pixal3d-image-to-3d.graft) | GLB | 24 s (7.5 s) | 17.9 GB | 24 s, 8.7 GB | – |
| [Splat training from an orbit video](../assets/templates/splat-orbit-video-to-splat.graft) | 177,000 Gaussians after 3,000 steps | – | 14.6 GB | ran, solving 9.4 GB | 36 frames only, 7.3 GB |
| [Apple Sharp photo to 3D splat](../assets/templates/sharp-image-to-splat.graft) | 1.2 million Gaussians | – | 6.9 GB | 6.9 GB | 6.9 GB |
| [Apple FLiTo photo to 3D splat](../assets/templates/flito-image-to-splat.graft) | 850,000 Gaussians | – | 5.6 GB | 5.6 GB | 5.6 GB |
| [Apple FLiTo photo to 3D model](../assets/templates/flito-image-to-mesh.graft) | GLB, 940,000 faces | – | 8.2 GB | 8.2 GB | 6.8 GB |
| [SeedVR2 restore and upscale a picture](../assets/templates/seedvr2-upscale.graft) | 1280x720 | 2.1 s | – | 2.1 s | 2.1 s |
| [RelayVSR video upscale](../assets/templates/relayvsr-video-upscale.graft) | 2560x1536, 81 frames | 40 s | 13.9 GB | 42 s, 12.0 GB | 54 s, 7.8 GB, 36 dB |

- **Time** is the whole run, from Run to the saved file. Behind it, in brackets, is the sampling alone: the rest is loading, decoding and
  saving, and grows when the files come from a slow disk.
- **Memory** is the most Graft's worker held on the card, read once a second. "–" in that column means the run was too short to read it.
- **Card limited to 12 or 8 GB:** the same workflow on the same 24 GB card, with the rest of its memory taken by another program, so that Graft had
  12 or 8 GB. It was not a real 12 or 8 GB card: that one can be slower, and the desktop takes a part of its memory. "–" means not run.
- A figure in **dB** says how close the limited result is to the one of the full card (the higher the closer; all here are at about 35 or more). Without
  one the pictures, or the frames compared of a clip, are equal bit for bit. 3D models were not compared this way.
- **\*** The prompt was encoded in an earlier run and came from [Graft's cache](text-encoder-cache.md), so the text encoder's time and memory
  are not in the row. The first run with a new prompt takes longer. A text encoder that does not fit the card is streamed from system
  memory; on the limited card that step was checked for SD 1.5, SDXL and Anima only.

The splat rows were measured for 0.1.4; their limits were set on PyTorch, not by filling the card. Splat training ran at 12 and 8 GB with
1,000 training steps.

Speech, music, sound for video, video upscaling, Pixal3D and the other Wan models have their earlier measurements on their family pages.

## Known limits

- Graft needs an NVIDIA graphics card for these models. Without one the library marks small picture, sound and speech models "Slow without a
  graphics card": they run on the processor, a picture takes minutes there. All others say "Needs a graphics card".
- The video workflows are sized for a card with 24 GB. Six of them also ran with the card limited to 12 GB
  ([Times and memory](#times-and-memory)). What does not fit is streamed from system memory ([Memory](#memory)).
- Hands and small faces blur in fast movement. VACE 1.3B breaks them most; VACE Fun A14B holds up better.
- MAGREF and Wan Animate keep a person's face only when it is large in the picture and the clip. Use a close shot.
- HuMo can leave the mouth open in the last one or two frames, and HuMo 1.7B draws thin black lines at the top and bottom.
- InfiniteTalk tends to hold a smile in the pauses of the speech.
- HunyuanVideo 1.5 turns small, distant lettering into scribble.
- There is no inpainting for the Wan models and FLUX 3.
- Wan Animate, InfiniteTalk, Wan S2V and Qwen-Image-Layered cannot crop to an exact size. The other models give the size you ask
  for ([exact sizes](workflows.md#exact-sizes)).
- The 3D models make one object per run, and guess the sides the photo does not show.
- TRELLIS.2 is weak on fur, which is the model's own limit ([#159](https://github.com/afterlab/graft/issues/159)). Its 1024 cascade does much
  better than the 512 template, and Pixal3D made a clearly better fox from the same photo.
- Pixal3D needs the field of view of the square around the object, which is narrower than the photo's. With too wide a one, loose parts can
  float beside the object; the template uses 20 degrees ([#160](https://github.com/afterlab/graft/issues/160)). Its models stand as the camera saw them, so a photo
  taken from above gives a tilted one.
- GFPGAN and RestoreFormer++ draw a likely face, not the lost one, and tend to smooth freckles away.
- SeedVR2 is a little softer in the few frames where two batches of a clip join. RelayVSR at 2x leaves a very faint grid on flat areas.
- SeedVR2 and RelayVSR hold the whole clip in memory: keep long or very large clips to a range.
- RelayVSR runs a frame that does not fit the card in overlapping parts: 2560x1536 (4x from 640x384) in two with a card limited to 8 GB. Fine
  texture is then a little different, and slightly softer where the parts overlap ([what was measured](families/relayvsr.md#measured-for-011)).
- InstantID (SDXL) can give hard contrast; lower its IP-Adapter or ControlNet strength.
- SAM 3 can leave specks in the mask of a drawing.
- The prompt upsampler of FLUX 3 needs the `system_prompts.json` of its release beside its file; Graft may not ship it.
- The words "film grain" make FLUX.1 draw dark film edges at the sides of the picture.
- v-prediction anime checkpoints made for tags stay very saturated on short prompts in plain language.
- H3 Image to Splat takes about 3.5 hours as shipped (an estimate). Its two trainings are set to 3,000 steps where the authors use
  30,000, which anyone can raise: 3,000 and 10,000 looked almost the same in our test of the final training, the first training was only
  run with 3,000, and 30,000 was never run. It solves 124 frames where the authors solve 170, is softer than the authors' result, and has
  never run from start to end in one go at full size ([family page](families/h3-image-to-splat.md)).
- Tatami draws the corrugation of corrugated metal flatter than the authors' maps show ([family page](families/tatami.md)).
- Remesh leaves open edges on meshes that are open inside, as those of TRELLIS.2 are.
- Sand3D programs are not sandboxed on macOS (there is no macOS release).
- On Windows this release was tested by automated tests only.
- MMAudio's 16 kHz model gives about 4 seconds of sound and then silence on a slideshow of still pictures; use the 44.1 kHz
  model there, or a clip with movement. Its sound is mono.
- Speech and music were measured and read from spectrograms against reference runs; how they sound varies with the voice,
  the seed and the prompt. Chatterbox Turbo's `[chuckle]` is not always a clear laugh, and ACE-Step 1.5 can end a song early
  with a few seconds of silence.

The pages in [families](families/) have the files, settings and limits of each model.

## Getting a model

The [Model library](#the-model-library) has every model, with its size and licence. The **Models** tab on the right of the window has what the open
workflow still needs. The search of both also takes a Hugging Face repository, a Civitai page or a link.

When a workflow needs a file you do not have, its node says so in the field ("needs Qwen3-VL-8B text encoder"). Open the list there:
for 249 files, among them those of nearly all workflows Graft ships with, it has a **Download** with
the size and the licence. Where a model comes in several sizes, it is the largest that fits your graphics card. The Models tab offers the
same one. The node takes the file as soon as it has arrived. For the other models,
download the files from the model's page; its page in [families](families/) says which ones and where they go.

A model file you already have outside Graft's folders can be brought in by the Assistant or an agent: give its path. It says what the file is and where it would go,
and after your yes copies, moves or links it; nothing is overwritten ([MCP](mcp.md#memory-and-model-files)).

To get everything a workflow needs at once, press **Download all** under "This workflow needs" in the Models tab, or ask the assistant to
"install what this workflow needs". The button names the size of all of it; the assistant shows one list (names, sizes, sources, licences and
what they leave out, free disk space) and downloads nothing before you agree. The download goes on in the background, also after a restart, and
can be paused. Then the inputs are filled in and the workflow is ready to run.

### Downloads

Every download is in one list, wherever you started it: the library, the Models tab, the list of a node, the Assistant or an agent.
Two places that ask for the same file share one download.

- **Before it starts** you see the size. Graft asks first only when there is something to know: the licence has limits or is not known to
  Graft, the model needs your own access, or the disk has too little room (Graft always leaves some of it free, `[storage] keep_free_gb`).
- **While it goes on** its button turns into the progress, with Pause and Cancel. The Models tab shows it too, with speed and time left. Cancel
  asks before it deletes what has arrived.
- **When Graft closes** or the connection is lost, what has arrived stays, and the download goes on from there. A paused one stays paused.
- **At the end** the size is checked, and the checksum when the source publishes one. A file that is cut or different never counts as installed.
  The finished ones stay listed on the Downloads page of the library until you press Clear list.

Graft reads every file header to tell what a file is (kind, architecture, storage type) instead of trusting its name, keeps
an index of what it found, and never renames or changes your files. It moves one to the trash only when you say so.

## File formats

This table says which files the loaders read. It names more variants than the list above; those have not had a full run.

| Family | Files Graft loads |
|---|---|
| Z-Image (Turbo, Base) | diffusion models as bf16, fp8, int8, NVFP4 or GGUF, the Qwen3-4B text encoder and the FLUX autoencoder; [family page](families/zimage.md) |
| Qwen-Image 2.1 (and Turbo) | transformers in the quantised formats or GGUF, the Qwen3-VL-8B text encoder, the RGBA VAE; edit and multi-reference input; [family page](families/qwen-image-21.md) |
| SenseNova U1.6 | the 8B-MoT as the ComfyUI int8 ConvRot or bf16 single file, the release's bf16 folder or its GGUF files (the bf16 and GGUF files are checked by their headers; the runs used int8), its tokenizer, the 8-step and 4-step LoRAs; text to image, editing with one or more pictures and self-correction in its own nodes; [family page](families/sensenova-u1.6.md) |
| Unlimited-SVG | the release's folder (its bf16 file with the index, config and tokenizer), read by its header; GGUF, MLX and fp8 copies are refused; a picture to an SVG in its own nodes; [family page](families/unlimited-svg.md) |
| Ideogram 4.6 dev | the int8 ConvRot or bf16 transformer, the Qwen3-VL-8B text encoder, the FLUX.2 VAE, the step, outpaint and restore LoRAs and the magic prompt LoRA; edits with references; [family page](families/ideogram-4.6.md) |
| Krea 2 (Turbo, Raw) | transformers and the Qwen3-VL-4B text encoder, with reference editing; [family page](families/krea-2.md) |
| Qwen-Image (20B, 2512) | transformers in the quantised formats or GGUF, the Qwen2.5-VL-7B text encoder and the Wan 2.1 / Qwen-Image VAE; Edit 2509 and 2511 (pictures as references) and Layered (RGBA layers, with PSD export and import); [family page](families/qwen-image.md) |
| Comfy Tatami | five map LoRAs, three Marigold v2 VAEs and three stored prompts on Qwen-Image-Edit 2509 (int8 ConvRot or Q4_K_M GGUF); one picture to base colour, normal, height, roughness and AO in its own node; [family page](families/tatami.md) |
| Anima | the Cosmos-Predict2 2B anime model (its LLM adapter is inside the file), the Qwen3 0.6B text encoder and the Qwen-Image VAE; [family page](families/anima.md) |
| MOSS-Image | the 5B DiT (Base, SFT and fine-tunes), the Qwen3.5-9B text encoder and the FLUX.2 VAE, with edit LoRAs; [family page](families/moss.md) |
| FLUX.2 (klein 4B and 9B, dev) | transformers as bf16, fp8 or GGUF, the Qwen3 or Mistral-Small-3 text encoder and the FLUX.2 VAE (and its small decoder), with reference editing; [family page](families/flux2.md) |
| FLUX 3 Image Klein | distilled and base transformers (GGUF), the Qwen3-VL-4B text encoder, the FLUX.2 VAE, layout boxes and the prompt upsampler; [family page](families/flux3.md) |
| FLUX.1 Krea dev and Kontext dev | the FLUX.1 files below, with reference editing for Kontext; [family page](families/flux1-krea-kontext.md) |
| Stable Diffusion 1.5 | single-file checkpoints and textual-inversion embeddings; [family page](families/sd15.md) |
| Wan 2.1 and Wan 2.2 | video DiTs (T2V, I2V, first/last frame, TI2V 5B, the A14B experts) as bf16, fp8, quantised formats or GGUF, the umT5-XXL text encoder, the Wan 2.1 or 2.2 VAE and CLIP ViT-H for image conditioning; Fun Control and Camera, SCAIL-2, VACE, S2V, Animate, MAGREF, HuMo and InfiniteTalk on the same network; [Wan](families/wan.md), [control](families/wan-control.md), [S2V and Animate](families/wan-s2v-animate.md), [MAGREF and HuMo](families/wan-magref-humo.md), [InfiniteTalk](families/wan-infinitetalk.md) |
| Loxi-Edit | the release's folder: two Wan 2.1 T2V 1.3B experts (bf16 as released, or the storages the Wan loader reads) and the text context `replace.npz`, with the Wan 2.1 VAE; character replacement in a video, four steps per chunk; [family page](families/loxi-edit.md) |
| LTX-2.5 | the 22B audio-video transformer (distilled or dev, GGUF, fp8 or bf16), the Gemma 4 text encoder, the video and audio VAEs and the latent upscalers; pack `graft-ltx`; [family page](families/ltx-2.5.md) |
| SANA-Video 2.5 | the few-step and base transformers (bf16 single files or comfy_quant int8, fp8 and w*a8 repacks), SANA's Qwen3-VL-4B-Instruct text encoder folder, the LTX-2.5 video VAE and the MiniMax H3 audio VAE (the runs used the int8 few-step repack); pack `graft-ltx`; [family page](families/sana-video-2.5.md) |
| HunyuanVideo 1.5 | 480p and 720p T2V and I2V transformers, the 720p and 1080p super-resolution stage, the Qwen2.5-VL-7B and byT5 text encoders and its VAE; pack `graft-hunyuan-video`; [family page](families/hunyuan-video-15.md) |
| MiniMax H3 and H3-Image | the video-with-sound DiT and the image DiT, their text encoder and the video, audio and image VAEs; [family page](families/minimax-h3.md) |
| Frame interpolation | RIFE and FILM files; [family page](families/frame-interpolation.md) |
| ACE-Step 1.5 | the DiT, the 5 Hz language model, the VAE and the text encoder; text to music, repaint and extract; pack `graft-music`; [family page](families/ace-step.md) |
| ACE Music V1 Flash | the DiT, the looped language model and the audio decoder, with streamed playback; [family page](families/ace-flash.md) |
| YuE2 | lyrics and style tags to a song through an ABC score you can edit; [family page](families/yue2.md) |
| MiniMax Music 3 | a structured music caption and lyrics to a song of up to 6 minutes; [family page](families/minimax-music3.md) |
| MOSS-SoundEffect | the DiT, the Qwen3-1.7B text encoder and the DAC autoencoder; text to sound effect and ambience, up to 30 s; [family page](families/moss-soundeffect.md) |
| Stable Audio 3 | small music, small sfx and medium models, the VAE and the text encoder; text, variation, inpaint and continuation; [family page](families/stable-audio-3.md) |
| Stem separation | BS-RoFormer, Mel-Band RoFormer and Demucs files; pack `graft-stems`; [family page](families/stems.md) |
| MMAudio | the 16 kHz and 44 kHz models for sound made to fit a video; pack `graft-mmaudio`; [family page](families/mmaudio.md) |
| Speech (Kokoro, Chatterbox, Qwen3-TTS, VoxCPM2, OmniVoice) | model folders for text to speech and voice cloning; pack `graft-tts`; family pages [Kokoro](families/kokoro-tts.md), [Chatterbox](families/chatterbox-tts.md), [Qwen3-TTS](families/qwen3-tts.md), [VoxCPM2](families/voxcpm2.md), [OmniVoice](families/omnivoice.md) (weights for non-commercial use) |
| Whisper | the transformers folder of a Whisper model for transcription with word timestamps, SRT and WebVTT output; pack `graft-tts`; [family page](families/whisper.md) |
| Cohere Transcribe | the transformers folders of Transcribe 2.0 and Nano for transcription in 14 languages with word timestamps, and the timing of a known text; pack `graft-tts`; [family page](families/cohere-transcribe.md) |
| Hunyuan3D 2.1 | the shape DiT (ShapeVAE and DINOv2 inside the file) and the paint model for PBR textures; image to a textured 3D mesh; pack `graft-3d`; [family page](families/hunyuan3d.md) |
| TRELLIS.2 | the sparse-structure, shape and texture flows (512 and 1024 cascade), the SC-VAE decoders and the DINOv3 image encoder; image to a game-ready GLB; pack `graft-3d`; [family page](families/trellis2.md) |
| Pixal3D | pixel-aligned image to 3D from one picture or several views, through the 1024 cascade, with the TRELLIS.2 decoders; pack `graft-3d`; [family page](families/pixal3d.md) |
| Direct3D-V3 | the 512, 1024 and 1536 stages (1.1 and 1.0; bf16, fp16 or float32) and the DINOv3 ViT-H+/16 image encoder; a coarse mesh and a picture to a detailed mesh; pack `graft-3d`; [family page](families/direct3d-v3.md) |
| Apple Sharp | the release's checkpoint (a weights-only PyTorch pickle); a photo to a 3D Gaussian splat in metres, and the release's camera moves; pack `graft-3d`; [family page](families/sharp.md) |
| Apple FLiTo | the 1-step diffusers folder (bf16 or fp32 as stored; Apple's Lightning checkpoints are refused); a cut-out photo to a 3D Gaussian splat or a coloured mesh in one step; pack `graft-3d`; [family page](families/flito.md) |
| Splat training | the multi-view Depth Anything 3 checkpoints (DA3-LARGE-1.1, DA3-BASE, DA3-SMALL) for the cameras of an orbit video; MCMC 3DGS training to a 3D Gaussian splat, camera rings, camera guides, reference views and fine-tuning, on a pure PyTorch rasteriser; packs `graft-control` and `graft-3d`; [family page](families/splat-training.md) |
| H3 Image to Splat | one picture to a full-sphere splat: a floorless redraw, an eye-level orbit, guided orbits from a coarse splat's depth-clay guides, RelayVSR, training, and a second stage of 2 MP relay-hires rings with the DMAD 4-step LoRA and Real-ESRGAN x2plus before a fine-tune; packs `graft-core-nodes`, `graft-restore` and `graft-3d`; [family page](families/h3-image-to-splat.md) |
| Sand3D | no model files: Sand3D programs (Python text) to GLB and OpenUSD (`.usda`) with parts and joints, run confined in an environment of their own with bpy (GPL-3.0); pack `graft-sand3d`; [family page](families/sand3d.md) |
| Dust | the 9B, 4B and 2B ComfyUI single files (int8 ConvRot, w4a8 and bf16; the language model, the vision tower and lm_head in one file), read by Load LLM as Qwen3.5 (the header checked for all six; the runs used the 9B int8); a photo, four views or a text to a Sand3D program; [family page](families/dust.md) |
| SeedVR2 | the 3B and 7B one-step restoration transformers (fp8 or fp16) and the video VAE, for image and video upscaling; pack `graft-restore`; [family page](families/seedvr2.md) |
| RelayVSR | the reference model and the streaming decoder for 4x and 2x video super-resolution; pack `graft-restore`; [family page](families/relayvsr.md) |
| ObsSplat | the space-time video super-resolution file (RAFT flow, RVRT-128 encoder, float32 splatting) and its LoRA adapters; x2 to x8 in space and x1 to x8 in time; pack `graft-restore`; [family page](families/obssplat.md) |
| Overtone | the base and small audio restoration networks (a file and its JSON); sound of any rate to 48 kHz stereo; pack `graft-restore`; [family page](families/overtone.md) |
| Kandinsky ImageSR | the 2.0 and 2.0 Flash bundle folders for one-step picture clean-up and 2x or 4x upscaling, with the FLUX.1 VAE; pack `graft-restore`; [family page](families/kandinsky-imagesr.md) |
| Kandinsky VSR | the 6.0 VSR 2.0 bundle folder (the pi-Flow distilled SR transformer and the x2 / x4 latent upscalers) and its video VAE folder (KVAE), for x2, x2.25 and x4 video upscaling; pack `graft-restore`; [family page](families/kandinsky-vsr.md) |
| TaoMate-RefVSR | the release folder (the generator adapter for MiniMax H3 Ref2VA and its latent upsampler), for x2, x3 and x4 video upscaling with reference pictures, on the Ref2VA transformer (Q4_K GGUF ran; int8 and bf16 load as stored); pack `graft-restore`; [family page](families/taomate-refvsr.md) |
| Face restoration | GFPGAN v1.4 and RestoreFormer++ networks (detection with YuNet, feathered paste-back); pack `graft-restore`; [family page](families/face-restore.md) |
| SDXL | single-file checkpoints with eps, v-prediction or v-prediction with zero-terminal SNR (detected from the file), SD-family VAEs including decoder-only files |
| FLUX.1 dev and schnell | transformers as bf16 or fp8 safetensors or GGUF; CLIP-L and T5-XXL text encoders as fp16, fp8 or GGUF; the FLUX autoencoder |
| LoRA | kohya, LyCORIS LoCon (with Tucker), LoHa, LoKr, full diff, DoRA, OFT, BOFT and GLoRA, for every family above (kohya, XLabs, diffusers, ai-toolkit and musubi layouts), streamed or baked |
| ControlNet | SDXL ControlNets (including union models) and FLUX ControlNets, Fun ControlNet Union patches (Z-Image, Qwen-Image) and the Anima LLLite depth patch, with Canny, depth (Depth Anything V2 and 3), normal, line art, soft edge (HED), scribble, M-LSD, segmentation, pose (DWPose, with a 2D pose editor) and tile preprocessors |
| IP-Adapter and identity | SDXL IP-Adapters with a CLIP vision encoder, the XLabs FLUX IP-Adapter, InstantID and PuLID (SDXL and FLUX, with ArcFace face similarity), and FLUX Redux style models |
| Upscalers | ESRGAN, SwinIR and the other architectures [spandrel](https://github.com/chaiNNer-org/spandrel) reads |
| Detection | ultralytics box and segmentation detectors, Segment Anything, SAM 3 (text prompts, exemplars, video tracking) and BiRefNet background removal |
| Language and caption models | GGUF or safetensors LLM and vision-language models for prompt enhancing, Describe, Florence-2 captions and the WD tagger; see [Captions and prompt enhancers](captioning.md) |
| Remeshing | no model files: Instant Meshes (field-aligned quads and triangles), adapted to Rust from [wjakob/instant-meshes](https://github.com/wjakob/instant-meshes) under its BSD-style licence ([notice](../crates/graft-mesh/src/instant/SOURCE.md)); [how to use it](#even-quads-or-triangles-remeshing) |
| Colour | `.cube` LUTs |

Other families (for example other diffusion transformers saved as checkpoints) are indexed and listed as
`unsupported` with the reason, so a picker never offers a file that would fail. New families come as plugins;
see [Porting a model](porting-a-model.md).

## Model folders

Add your folders in Edit > Preferences… > Models (Add Folder…; Up, Down and Remove… reorder and
drop them), or in `~/.config/graft/config.toml` (on Windows `%APPDATA%\graft\config\config.toml`):

```toml
[[models.roots]]
path = "/path/to/ComfyUI/models"

[[models.roots]]
path = "/mnt/models/flux"
layout = "flat"
```

| Key | Meaning |
|---|---|
| `path` | the folder; everything below it is indexed |
| `layout` | `comfy` (default): the folder name at the top, or one folder down when the root holds one models folder per family (`ltx/vae`), hints the kind (`checkpoints`, `loras`, `vae`, `diffusion_models` or `unet`, `text_encoders` or `clip`, `upscale_models`, `controlnet`, `ipadapter`, `clip_vision`, `sams`, `ultralytics/bbox`, `ultralytics/segm`, `annotators`, `frame_interpolation`, `facerestore_models`, `mesh_models`, `luts`). `flat`: the header alone decides |
| `read_only` | `true` (default): Graft only reads the folder. `false`: you can move its models to the trash in the library (Allow Trash… in Preferences > Models). A folder that is part of a ComfyUI install is only read either way |

The header decides the architecture in both layouts; the folder only decides the kind of files whose format is
never parsed (pickles, `.cube` files) and of files no rule recognises.

Graft also has a folder of its own, `~/.local/share/graft/models`, which is always indexed and is where
downloaded models go. In the app, an empty model picker has Open folder for it (the
subfolder for the kind it wants, such as `checkpoints`) and Add model folder…, which opens Preferences > Models
where the folders are listed. Add Folder… there also finds the model folders of a ComfyUI or Automatic1111 install. The `merges` folder in the outputs folder is indexed too: merged and baked checkpoints are in the pickers
as soon as they are saved. Instead of the config file you can set `GRAFT_MODEL_DIRS` to a list of folders
separated by `:` (`;` on Windows); it replaces the configured list for that process.

A text encoder node (Load text encoder) lists only the files its family takes (Qwen3-VL-8B for Qwen-Image 2.1, and
so on). When a template's encoder is not installed, the node says which one it needs and offers it for download
(`graft models download graft.core qwen3vl-8b-int8` on the command line); a CLIP or T5 file loaded there fails with
what the file is and which encoder the family needs.

The app keeps the index current while it runs, and every command brings it up to date when it starts.
`graft models scan` also prints what it found:

```sh
graft models scan
graft models list
graft models list --kind checkpoint
graft models list --kind lora --json
```

A model is named by its path inside its folder, as `graft models list` prints it
(`checkpoints/my-sdxl-model.safetensors`). `--json` adds the detected prediction type, storage type,
capabilities and the rule that matched. Files are hashed (SHA-256) when a run first needs them; workflows
record the hash, so a renamed or moved file is still found. A file that is still being written is listed at once and read
for its hash once it has stopped changing.

## The Models panel

Models is a tab of the right sidebar, beside Outputs (Ctrl+5, or its button at the right end of the status bar). It is small on purpose; the
[library](#the-model-library) has everything, and **Model library** under its search goes there. From top to bottom, and only when there is something:

- **This workflow needs**: the models of the workflow on screen, with the size of each missing one, and one **Download all** for them and what
  else is missing. A template asks for a kind of model, not a file: any file of that kind will do. The number beside the Models button
  in the status bar counts the missing ones.
- **Downloads** that go on or need you: progress, speed, time left, Pause, Resume, Retry and Cancel. While one runs, the Models button shows how far
  it is. **All downloads** opens the page with the finished ones.
- **Used last**: the eight models you used last. A click opens its page; drag one of your own files onto the canvas to add its loader. The "…"
  menu (or a right click) has Open Its Workflow or Add to the Workflow, Details, Show in Folder, Unload from Memory and Move to Trash. A model that is in memory now says so.
- **Try something new**: two models that fit your card and that you do not have.

The search looks through your models and those you could download, and takes a link. With the keyboard, Down goes from the search into the
list and Up back; Escape clears the search first, then closes the panel. The ⋮ menu has Installed, Downloads, Rescan and Model folders….

Memory is in the Run menu: Free VRAM, Unload All Models and Clear Results.

### The list on a node

The model field of a node opens the same kind of list for that input alone. First come the files you used last, then all others that fit it, each with its
size; a file that does not fit is not there. Below, **To download** offers what else would do, the best for your PC first, and says how many
more the library has.

## Pickle files

Some model formats (`.pt`, `.pth`, `.ckpt`, `.bin`) are Python pickles, which can run code when they are opened.
Graft reads only the weights in them: tensors, plain lists and dictionaries, and plain numbers. An ultralytics detector
also holds its network, so for detectors the layer classes of PyTorch and ultralytics are allowed. A file that holds
anything else is refused before any of it runs, and the message names what it holds. Use a `.safetensors` version of that
model, or a file with its weights alone (a state dict).

## Models that plugins declare

A plugin can declare the weights its nodes need (source, licence, size and SHA-256 of every file). Graft
offers them in the model picker, and in the Model library with its size, source and
licence; Download there starts it, with one question when the licence has limits. A download a
plugin or an agent asks for shows the approval dialog, with Download as the default button. From the command line:

```sh
graft models declared
```

`graft models download <plugin> <model>` asks first (size, source, licence), then downloads resumably with
hash checks into `~/.local/share/graft/models/<kind>/<plugin>/` (another folder: Preferences > Models > Download
folder, or `download_dir` under `[models]`; a folder set in the app is used
and searched at once, and the models in the one before it stay listed). For gated Hugging Face repositories,
`graft models token set` stores your token in the OS keychain (`graft models token remove` takes it out); it is sent to huggingface.co only. The built-in
packs declare 243 models this way; `graft models declared` lists them.

## Gated models

Some models on Hugging Face (Ideogram 4.6 dev is one) can only be downloaded by someone who has accepted the owner's terms. Graft
cannot accept them for you and ships no token of its own. To download one:

1. Open the model's page on Hugging Face with your own account and accept its terms there.
2. Make a **read** token in your Hugging Face account settings (Access Tokens).
3. Paste it in Preferences > Models > Hugging Face token > Set…, or run `graft models token set`. It is kept in the OS keychain.

Each user uses their own token, and Graft sends it to huggingface.co only, and only for models that are gated. Download on a gated model
says so before anything is fetched, with a button for the page of the terms and one for the token; when the token is stored, a download that
waited for it goes on. If a download is refused, see
[Troubleshooting](troubleshooting.md#common-problems).

## Memory

Preferences > Performance > Memory has the limits below: how models use the graphics card, how much RAM models and results may keep, and how much stays
free for other programs. **Automatic** is right for most computers and shows what it comes to. The same settings are in the config file:

```toml
[workers]
memory_mode = "auto"      # auto | gpu | model_offload | sequential_offload
idle_timeout = 600        # seconds before an idle worker exits and frees its memory
```

`auto` picks a mode from the free VRAM: the whole model on the card when it fits, else streamed, which means that its blocks wait in RAM and each
one is on the card only while it works. When a node runs out of memory all the same, Graft runs it again with at most half as much of the model
on the card, and a last time with one block at a time. It remembers this for the same model and size until its Python stops, which happens after
`idle_timeout` seconds without a run. The other modes are fixed: there Graft does not try again.

Loaded models stay resident between runs, so a second run with the
same models starts at once. Run > Free VRAM (Ctrl+Shift+M: idle models move to RAM) and Run > Unload All
Models (idle models leave VRAM and RAM) give memory back without quitting, and the `Free VRAM` node does it
between two stages of one workflow (see `examples/flux-free-vram-sdxl.graft`).

Graft also keeps the results of the last runs in memory, so steps that did not change are not computed again. Both
have a limit, and the defaults follow the RAM of the machine:

```toml
[workers]
ram_budget_mb = 38000       # models kept in RAM; default 60 % of the RAM, 0 = no limit

[cache]
memory_mb = 8000            # results in RAM; default an eighth of the RAM, 1 to 16 GB
memory_vram_mb = 2000       # results on the card; default a tenth of it, at most 2 GB
memory_keep_free_mb = 8000  # RAM left for everything else; default an eighth of the RAM, 1 to 8 GB, 0 = not watched
memory_entries = 2048       # how many steps at most
```

When a limit is reached, or less than `memory_keep_free_mb` is available on the system, the oldest results go first, then
idle models; what a running job needs stays. Click the VRAM and RAM readings in the status bar to see what models
and results hold. Clear results there, or Run > Clear Results, gives the memory of the results back; the next run then
computes every step.
