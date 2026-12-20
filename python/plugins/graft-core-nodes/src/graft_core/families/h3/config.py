"""MiniMax H3 (video with sound) numbers the weights cannot give (diffusers `modular_pipelines/minimax_h3` and
`schedulers/scheduling_minimax_h3.py`, Apache-2.0; configs/minimax_h3/SOURCE.md). Sizes are read from the file."""

from __future__ import annotations

from graft_core.video import frames as video_frames

LATENT_CHANNELS = 24
AUDIO_CHANNELS = 32  # latent channels of one stereo channel (the audio VAE is mono; Graft's latent holds both, 64)
STEREO = 2
SPATIAL = 16
PATCH = 2  # video latents patchified (1, 2, 2) into 96-wide rows
CANVAS_MULTIPLE = SPATIAL * PATCH  # 32
FPS = 24
AUDIO_LATENTS_PER_SECOND = 40  # 800 samples at 32 kHz: one rotary unit per audio latent = 24 fps x 5/3
FRAMES_PER_CHUNK, LATENTS_PER_CHUNK = 17, 5
FRAMES_RULE = f"{FRAMES_PER_CHUNK}n+{LATENTS_PER_CHUNK}->{LATENTS_PER_CHUNK}n+2"  # 17n+5 pixel frames -> 5n+2 latent frames
RULE = video_frames.parse_rule(FRAMES_RULE)

# Rotary time: one latent frame spans 5/3 x (1, 4, 4, 4, 4) units; the spatial axes are centred on the unit interval over
# the square root of the latent area and scaled by 32 (as H3-Image).
ROPE_FRAME_RESCALE = 5.0 / 3.0
ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
ROPE_SPATIAL_SCALE = 32

# Two flow schedules in one sampler run: video shift 12, audio shift 3, each over linspace(1, 0, steps + 1) (the terminal 0 is
# a grid point, so diffusers' num_inference_steps = Graft's steps + 1). Guidance-distilled: one forward per step, no CFG.
VIDEO_SHIFT = 12.0
AUDIO_SHIFT = 3.0
# Default step count (what a Sampler fed by H3 is set to): the release takes it as an argument; the templates use 20, as
# ComfyUI does (docs/families/minimax-h3.md: 24 and 49 steps look alike, 8 is a draft). Turbo LoRAs: 4 or 8.
STEPS = 20

KEYFRAME_T = 0.999  # the t (1 = clean) keyframe rows are noised to and held at (max(t, 0.999) per step)

# The release's canvas: short edge 768, area capped at 768 x 1344 (both rounded to 32); 5 to 15 s at 24 fps. Shorter clips
# (down to 22 frames) run but are outside what the release was trained for (UNCONFIRMED quality).
CANVAS_SHORT_EDGE = 768
CANVAS_MAX_PIXELS = 768 * 1344
MIN_SECONDS, MAX_SECONDS = 5.0, 15.0
MIN_FRAMES = 22
MAX_FRAMES = 345  # the longest 17n+5 within 15 s


def align_frames(frames: int) -> int:
    """Up to the next 17n+5 (n >= 1)."""
    return video_frames.valid_frames(RULE, max(int(frames), MIN_FRAMES), "up")


def latent_frames(frames: int) -> int:
    """5n+2 latent frames of an aligned 17n+5 frame count."""
    return video_frames.latent_frames(RULE, frames)


def audio_latents(frames: int) -> int:
    """Audio latents (per stereo channel) covering `frames` video frames."""
    return int(round(frames / FPS * AUDIO_LATENTS_PER_SECOND))


def tokens(frames: int, width: int, height: int, text: int = 300) -> int:
    """Rows of the packed sequence for a clip (text + video rows + both audio channels)."""
    return text + latent_frames(align_frames(frames)) * (height // CANVAS_MULTIPLE) * (width // CANVAS_MULTIPLE) + STEREO * audio_latents(frames)
