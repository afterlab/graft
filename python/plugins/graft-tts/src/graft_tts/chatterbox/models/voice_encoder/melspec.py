import numpy as np
import torch

from ...audio import mel_filters

_BASIS = {}


def mel_basis(hp) -> torch.Tensor:
    assert hp.fmax <= hp.sample_rate // 2
    key = (hp.sample_rate, hp.n_fft, hp.num_mels, hp.fmin, hp.fmax)
    if key not in _BASIS:
        _BASIS[key] = mel_filters(hp.sample_rate, hp.n_fft, hp.num_mels, hp.fmin, hp.fmax)  # (nmel, nfreq)
    return _BASIS[key]


def melspectrogram(wav, hp, pad=True):
    """Mel spectrogram (M, T) of a mono waveform; Chatterbox's voice encoder uses no pre-emphasis, power 2, amplitude mels."""
    assert hp.preemphasis == 0, "pre-emphasis is not used by the voice encoder"
    spec_complex = _stft(wav, hp, pad=pad)
    spec_magnitudes = spec_complex.abs()
    if hp.mel_power != 1.0:
        spec_magnitudes = spec_magnitudes ** hp.mel_power
    mel = mel_basis(hp) @ spec_magnitudes
    if hp.mel_type == "db":
        mel = _amp_to_db(mel, hp)
    if hp.normalized_mels:
        mel = _normalize(mel, hp)
    assert not pad or mel.shape[1] == 1 + len(wav) // hp.hop_size
    return mel.float().numpy()


def _stft(y, hp, pad=True):
    y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
    return torch.stft(y, n_fft=hp.n_fft, hop_length=hp.hop_size, win_length=hp.win_size,
                      window=torch.hann_window(hp.win_size), center=pad, pad_mode="reflect", return_complex=True)


def _amp_to_db(x, hp):
    return 20 * torch.log10(torch.clamp(x, min=hp.stft_magnitude_min))


def _normalize(s, hp, headroom_db=15):
    min_level_db = 20 * np.log10(hp.stft_magnitude_min)
    return (s - min_level_db) / (-min_level_db + headroom_db)
