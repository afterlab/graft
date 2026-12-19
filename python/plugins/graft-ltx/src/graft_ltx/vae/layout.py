"""Latent layouts of the LTX-2.x family, shared by the VAEs and the DiT package."""

from __future__ import annotations

from graft_core.toolkit.family import LatentLayout

ARCH = "ltx2"
FRAMES_RULE = "8n+1"
SAMPLE_RATE = 48000  # what the vocoder with bandwidth extension decodes to
MEL_RATE = 16000
AUDIO_RATE = 25.0  # audio latent frames per second (mel hop 160 at 16 kHz, 4x time downsampling)

VIDEO = LatentLayout(kind="video", channels=128, spatial=32, temporal=8, frames_rule=FRAMES_RULE, pixel_multiple=32, fps=24.0)
AUDIO = LatentLayout(kind="audio", channels=128, audio_rate=AUDIO_RATE, sample_rate=SAMPLE_RATE)
AV = LatentLayout(kind="av", channels=128, spatial=32, temporal=8, frames_rule=FRAMES_RULE, pixel_multiple=32, fps=24.0,
                  audio_rate=AUDIO_RATE, sample_rate=SAMPLE_RATE, parts={"video": VIDEO, "audio": AUDIO})
