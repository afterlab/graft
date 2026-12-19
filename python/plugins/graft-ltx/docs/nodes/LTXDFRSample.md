# LTX DFR pass

One DFR pass of LTX-2.5 distilled (the keyframe canvas): the clip is padded to whole segments of 3 or 4 latent frames and the model generates one extra single-frame keyframe at every segment border along with the video (mode slots), or re-denoises a canvas with the keyframes of the previous pass pinned at keyframe_strength (mode pinned, the spatial epilogue). Without keyframes it starts the canvas (stage 1, usually at half size); with the keyframes of a pass it continues it (stage 2 after LTX DFR upscale, seeded from the latent). frame_tiles > 0 tiles the network call (height and width in two, time in frame_tiles cut on the keyframe seams) and blends the predictions every step. freeze_audio keeps the audio as it is while the video still listens to it. Frame guides in the prompt (LTX frame guides at this size) are honoured; reference is an IC-LoRA reference video (the stage-1 latent at a fraction of this size). The output keeps the padded canvas: LTX DFR trim before decoding.

## Inputs

- **model** (`Model<ltx2>`)
- **positive** (`Conditioning<ltx2>`)
- **latent** (`Latent<ltx2>`): Joint latent: Empty LTX-2.5 latent (stage 1) or the latent of a previous DFR node.
- **DFR keyframes** (`Opaque<graft.ltx.dfr_keyframes>`, optional): The keyframes of a previous DFR node.
- **reference** (`Latent<ltx2>`, optional): IC-LoRA reference (e.g. the stage-1 latent); its size sets the scale.
- **seed** (`Seed`, default {"mode": "random", "value": 0})
- **sigmas** (`String`, default 1, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875): The pass's schedule without the final 0 (stage 1: the 8 distilled sigmas; stage 2 and the epilogue: 0.909375, 0.725, 0.421875). The first sigma is the noise the canvas starts at.
- **mode** (`String`, default slots): slots: generate the keyframes with the video; pinned: hold the given keyframes (epilogue).
- **keyframe_strength** (`Float`, default 1.0, advanced): Strength of pinned keyframes (1 holds them clean).
- **freeze_audio** (`Bool`, default false): Keep the latent's audio unchanged (the epilogue follows the stage-1 sound).
- **frame_tiles** (`Int`, default 0): 0: one network call per step; n: 2 x 2 spatial tiles and n tiles in time, blended each step.

## Outputs

- **latent** (`Latent<ltx2>`)
- **DFR keyframes** (`Opaque<graft.ltx.dfr_keyframes>`)

Node type `graft.ltx@1.0/LTXDFRSample`, category `video/ltx`.
