"""MiniMax H3 for Graft's own packs that build on it (TaoMate-RefVSR in graft.restore), reached as `graft_core.packs.h3`: the frame
grid, the video and audio VAEs, Ref2VA's prompt with reference pictures, and one transformer call on a latent with held rows and clean
sound (`held_velocity`). Nothing here is promised; it changes with the H3 family.

The grid: 24 fps, 17n+5 frames to 5n+2 latent frames (`align_frames`, `latent_frames`, `FRAMES_PER_CHUNK` frames per
`LATENTS_PER_CHUNK` latents), 16x in space, 24 latent channels; the sound at `AUDIO_SAMPLE_RATE`, `audio_latents(frames)` latents per
channel. `encode_video` returns the normalised latent (`LATENTS_MEAN` / `LATENTS_STD` are that table), `encode_frame` a reference
picture's latent as Ref2VA makes it."""

from __future__ import annotations

from graft_core.families.h3.audio_vae import SAMPLE_RATE as AUDIO_SAMPLE_RATE
from graft_core.families.h3.audio_vae import VAE_ID as AUDIO_VAE_ID
from graft_core.families.h3.audio_vae import encode as encode_audio
from graft_core.families.h3.config import (
    AUDIO_LATENTS_PER_SECOND,
    FPS,
    FRAMES_PER_CHUNK,
    LATENT_CHANNELS,
    LATENTS_PER_CHUNK,
    MAX_FRAMES,
    STEREO,
    align_frames,
    audio_latents,
    latent_frames,
)
from graft_core.families.h3.held import Held
from graft_core.families.h3.held import velocity as held_velocity
from graft_core.families.h3.ref2va import H3References, Ref
from graft_core.families.h3.ref2va import normalize as normalize_references
from graft_core.families.h3.text import TEXT_TAG, encode_prompt, encode_references
from graft_core.families.h3.video_vae import LATENTS_MEAN, LATENTS_STD
from graft_core.families.h3.video_vae import VAE_ID as VIDEO_VAE_ID
from graft_core.families.h3.video_vae import decode as decode_video
from graft_core.families.h3.video_vae import decode_workspace
from graft_core.families.h3.video_vae import encode as encode_video
from graft_core.families.h3.video_vae import encode_condition as encode_frame

__all__ = ["AUDIO_LATENTS_PER_SECOND", "AUDIO_SAMPLE_RATE", "AUDIO_VAE_ID", "FPS", "FRAMES_PER_CHUNK", "H3References", "Held", "LATENTS_MEAN",
           "LATENTS_PER_CHUNK", "LATENTS_STD", "LATENT_CHANNELS", "MAX_FRAMES", "Ref", "STEREO", "TEXT_TAG", "VIDEO_VAE_ID", "align_frames",
           "audio_latents", "decode_video", "decode_workspace", "encode_audio", "encode_frame", "encode_prompt", "encode_references", "encode_video",
           "held_velocity", "latent_frames", "normalize_references"]
