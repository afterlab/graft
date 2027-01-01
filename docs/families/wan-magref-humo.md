# Wan MAGREF and HuMo

Two models built on the Wan 2.1 network (see [Wan 2.1 and Wan 2.2](wan.md)); both use the Wan 2.1 VAE, the umT5-XXL text
encoder and the shared Sampler.

## MAGREF: any-reference video

MAGREF (MAGREF-Video/MAGREF, Apache-2.0) keeps one or more subjects (people, objects, a background) recognisable in a clip.
The checkpoint has the Wan 2.1 I2V 14B layout, so **Load Wan model** loads it (`expert` wan2.1). **Wan MAGREF reference to
video** lays up to eight pictures out on one white canvas at the video size (1, 2, 3, 4, 6 or 8 blocks, the smallest that
holds them, in the order given), each scaled to fit with white padding (a transparent background becomes white). The canvas
is encoded as the first frame with the region mask of the pictures, and its CLIP ViT-H features feed the image branch. The
canvas output shows the layout. Describe every subject in the prompt (hair, clothes, "one corgi with a blue collar") and
the shot: with a short prompt two subjects can appear twice. A face must be large on that canvas, or the clip shows somebody
else in the right clothes, with the release's code too: cut the picture to head and shoulders, and with two or more pictures
to the shape of their block (two at 832x480: 416x480 each, so a wide picture shrinks to half). Full-body shots keep clothes and
hair, not the face. The release's settings: 480p (832x480), 81 frames at 16 fps, 40 UniPC steps, CFG 5, sigma
shift 3 (**Set flow shift**, mode sigma_shift).

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | single-file MAGREF releases (bf16, fp8, GGUF); a bare-named file may be listed under the wrong kind until the registry rule is narrowed (pick it by file) |
| CLIP vision | `clip_vision/` | CLIP ViT-H/14 |

## HuMo: text, picture and audio to human video

HuMo (Phantom-video/HuMo, Apache-2.0) makes a clip of a person from a prompt, reference pictures and a speech or song track.
HuMo 17B is the Wan 2.1 14B network with 36 input channels (no CLIP branch), HuMo 1.7B the 1.3B network; both add an audio
projection and an audio cross-attention in every block. **Load Wan HuMo model** loads either (bf16, fp16, fp8, scaled fp8,
GGUF). **Wan HuMo to video** takes up to four reference pictures and the audio (encoded with Whisper-large-v3), and sets
HuMo's guidance: the Sampler's cfg is the text scale, `audio_scale` the audio one, `image_scale` the picture one (1.7B
only). The latent holds the clip plus one latent frame per picture; **Wan HuMo trim references** drops those frames before
**VAE decode video** (wire the audio there too to mux it into the clip). Without pictures the clip follows text and audio;
without audio, text and pictures.

| Setting | HuMo 17B | HuMo 1.7B |
|---|---|---|
| Steps, sampler, shift | 50, UniPC, 5 | 50, UniPC, 5 |
| Text scale (cfg) | 5 | 7 |
| Audio scale | 5.5 | 7.5 |
| Image scale | (through the text scale; above model time 980 the negative pass keeps the pictures) | 4 |
| Frames | 97 at 25 fps (480p and 720p) | 97 at 25 fps |

Describe the person of the pictures in the prompt too: hair, clothes, place. HuMo 1.7B needs it most: with a short prompt it
keeps the face but can invent patterns on the clothes. At 832x480 it draws six
black lines at the top and bottom, as the release's own code does.
The last one or two frames of a clip sit next to the reference pictures' frames and may show an open or skewed mouth.

Each step runs three passes (17B, pictures and audio; four in the first steps) or four (1.7B), as the release does.

| Role | Where | Notes |
|---|---|---|
| Transformer | `diffusion_models/` | single-file HuMo releases (`model.diffusion_model.` prefix or bare) |
| Audio encoder | `audio_encoders/` | Whisper-large-v3 (only the encoder is read) |

Limits: clips longer than 97 frames may lose quality (the release's note); the release's optional vocal separation is not
included (use a voice-only track). No watermark is applied by either upstream.

## Assets (@name)

With [assets](../contracts/core-api.md#11-assets-provisional), write `@name` in the prompt instead of wiring files: MAGREF takes up to eight pictures, HuMo up to four and the asset's sound. The prompt says what the asset is called and describes it at the first mention, because these models have no names for pictures.

## Measured for 0.1.0

 What the columns mean: [times and memory](../models.md#times-and-memory).

| Workflow | Result | Time (sampling) | Memory |
|---|---|---|---|
| [Wan 2.1 HuMo picture and speech to video](../../assets/templates/wan-humo-text-image-audio-to-video.graft) | 832x480, 97 frames | 53 min (52 min)\* | 21.4 GB |
| [Wan 2.1 MAGREF reference to video](../../assets/templates/wan21-magref-reference-to-video.graft) | 832x480, 81 frames | 19 min (18 min)\* | 22.7 GB |
| [Wan 2.1 HuMo 1.7B picture and speech to video](../../examples/wan-humo-1.7b.graft) | 832x480, 97 frames | 13 min (12 min)\* | 10.1 GB |
| [Wan 2.1 HuMo 17B picture and speech to video, 30 steps](../../examples/wan-humo-17b.graft) | 832x480, 97 frames | 32 min (31 min)\* | 21.4 GB |
| [Wan 2.1 MAGREF reference to video, 2 seconds](../../examples/wan21-magref-references.graft) | 832x480, 33 frames | 193 s (183 s)\* | 19.2 GB |
