"""Audio as tensors `[..., channels, samples]`: levels, lengths, channels, rates and spectra."""

from __future__ import annotations

from graft_core.audio.dsp import mel_filters, mel_spectrogram, power_to_db, resample as resample_sinc
from graft_core.audio.ops import (
    AudioError, concat, crossfade, fade, fit_audio, fit_length, gain, integrated_loudness, join_channels, match_channels, mix, normalize,
    pad, place_at, resample, sample_peak_db, to_mono, to_stereo, trim, true_peak_db,
)

__all__ = ["AudioError", "concat", "crossfade", "fade", "fit_audio", "fit_length", "gain", "integrated_loudness", "join_channels",
           "match_channels", "mel_filters", "mel_spectrogram", "mix", "normalize", "pad", "place_at", "power_to_db", "resample",
           "resample_sinc", "sample_peak_db", "to_mono", "to_stereo", "trim", "true_peak_db"]
