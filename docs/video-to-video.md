# Video to video

Restyle a clip by sampling from a partly noised copy of it: the clip is encoded with the family's video VAE, noised to a
denoise below 1 by the Sampler, and denoised under a prompt. Its motion and layout stay; the prompt changes the look.
Wan, HunyuanVideo 1.5 and LTX-2.5 use the same two steps.

- **Video to video latent** (`graft.core`, category latent/vae) takes a Video (Load video clip in memory mode), the
  family's VAE and optionally a frame rate (frames dropped or repeated, the duration stays), a start frame and a frame
  limit, and a size (centre crop or stretch). It cuts the clip to the family's frames rule (Wan and HunyuanVideo 4n+1,
  LTX 8n+1) and encodes it. It outputs the latent, the prepared clip and its frame count. For LTX the latent is a joint
  audio-video latent whose audio part is zeros, to be generated.
- **Sampler** at a denoise of about 0.5 to 0.7: lower keeps more of the source, 1 ignores it. For LTX leave the
  Sampler's denoise at 1 and set the video part's denoise with **Audio-video part sampling** (part video), so the audio
  starts from noise while the video starts from the clip. The distilled LTX-2.5 model keeps the layout and movement of the
  clip at 0.4 to 0.6, and the clip itself at 0.25; describe what is in the clip as well as the look you want.

Templates: Wan 2.1 video to video, HunyuanVideo 1.5 video to video, LTX-2.5 video to video. Each takes a source clip,
a prompt, size, number of frames to use, denoise and steps. The HunyuanVideo 1.5 one starts with a shipped clip of a
dancing man; pick your own clip in the others.

Limits: the whole clip is encoded at once in time chunks; a clip longer than the model's usual length needs context
windows (Context windows node) on the model. The source clip's own audio is not carried to the output.
