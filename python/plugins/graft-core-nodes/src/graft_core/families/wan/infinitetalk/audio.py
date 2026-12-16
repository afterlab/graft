"""Speech features of InfiniteTalk / MultiTalk (generate_infinitetalk.py `audio_prepare_single`, `get_embedding` and
`src/audio_analysis/wav2vec2.py`, Apache-2.0): 16 kHz mono, loudness-normalised to -23 LUFS (pyloudnorm's BS.1770 in the
release; Graft's own here), not zero-mean normalised (chinese-wav2vec2-base's preprocessor has do_normalize false); the
convolution features are linearly resampled to 25 per second (one per video frame) before the transformer, whose 12
layer outputs (the embedding output left out) are the features `[frames, 12, 768]`. A clip's windows are the 5 frames
around each of its pixel frames (clamped at the start; past the end the speech is mirrored, as the release extends its
last clip). The wav2vec2 file loader is S2V's (`families/wan/s2v/audio.py`)."""

from __future__ import annotations

import math

import graft as g
import torch
import torch.nn.functional as F

from graft_core.families.wan.infinitetalk.network import WINDOW
from graft_core.families.wan.s2v.audio import SAMPLE_RATE

TARGET_LUFS = -23.0


def prepare(audio: g.AudioValue, item: int = 0) -> torch.Tensor:
    """Item `item` of `audio` as 16 kHz mono `[S]` float32 at -23 LUFS (unchanged when silent or shorter than 0.4 s)."""
    from graft_core.audio.dsp import resample
    from graft_core.audio.ops import LOUDNESS_FLOOR, AudioError, integrated_loudness

    wave = audio.waveform[min(item, audio.waveform.shape[0] - 1)].float().mean(dim=0)
    if int(audio.sample_rate) != SAMPLE_RATE:
        wave = resample(wave, int(audio.sample_rate), SAMPLE_RATE)
    try:
        lufs = integrated_loudness(wave[None], SAMPLE_RATE)
    except AudioError:
        return wave
    if lufs <= LOUDNESS_FLOOR or abs(lufs) > 100:
        return wave
    return wave * 10.0 ** ((TARGET_LUFS - lufs) / 20.0)


def frame_count(samples: int, fps: float) -> int:
    """Video frames the speech covers (the release: int(duration x 25))."""
    return int(samples / SAMPLE_RATE * fps)


@torch.inference_mode()
def frame_states(model: torch.nn.Module, wave: torch.Tensor, fps: float) -> torch.Tensor:
    """`[frames, layers, width]` float32 (CPU): the convolution features resampled to one per video frame, then the
    transformer's layer outputs."""
    p = next(model.parameters())
    frames = frame_count(wave.shape[-1], fps)
    if frames < 1:
        raise g.UserError(f"the speech is too short for one frame at {fps:g} fps")

    def resample(_module, _inputs, out):  # the convolution features [1, 512, T] at 50 per second -> one per video frame
        return F.interpolate(out.float(), size=frames, mode="linear", align_corners=True).to(out.dtype)

    hook = model.feature_extractor.register_forward_hook(resample)
    try:
        out = model(wave[None].to(g.module_device(model), p.dtype), output_hidden_states=True)
    finally:
        hook.remove()
    return torch.stack([h.float() for h in out.hidden_states[1:]], dim=2)[0].cpu()


def windows(states: torch.Tensor, start: int, count: int) -> torch.Tensor:
    """`[count, 5, layers, width]`: for pixel frames start .. start + count - 1 the features of the 5 frames around each
    (indices clamped at 0; past the end mirrored back from the last frame)."""
    n = states.shape[0]
    centre = torch.arange(start, start + count)[:, None] + torch.arange(WINDOW)[None] - WINDOW // 2
    idx = centre.clamp_min(0)
    past = idx - n
    idx = torch.where(past >= 0, (n - 1 - past).clamp_min(0), idx)
    return states[idx]


def clip_starts(frames: int, length: int, motion: int) -> list[int]:
    """First pixel frame of each clip: clip 0 at 0, clip k at k x (length - motion), until a clip reaches the speech's end."""
    if frames <= length:
        return [0]
    return [k * (length - motion) for k in range(1 + math.ceil((frames - length) / (length - motion)))]
