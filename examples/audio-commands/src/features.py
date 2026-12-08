import torch
import torchaudio

FEATURE_CONFIG = {
    "sample_rate": 16000,
    "n_mels": 64,
    "n_fft": 1024,
    "hop_length": 160,
}


def make_mel(config):
    return torchaudio.transforms.MelSpectrogram(
        sample_rate=config["sample_rate"],
        n_fft=config["n_fft"],
        hop_length=config["hop_length"],
        n_mels=config["n_mels"],
    )


def extract_features(waveform, sample_rate, mel, config):
    target_rate = config["sample_rate"]
    if sample_rate != target_rate:
        waveform = torchaudio.functional.resample(waveform, sample_rate, target_rate)
    waveform = waveform.mean(dim=0)
    if waveform.numel() >= target_rate:
        waveform = waveform[:target_rate]
    else:
        waveform = torch.nn.functional.pad(waveform, (0, target_rate - waveform.numel()))
    features = torch.log(mel(waveform) + 1e-6)
    if not torch.isfinite(features).all():
        raise ValueError("В спектрограмме появились NaN или inf")
    return features.unsqueeze(0)
