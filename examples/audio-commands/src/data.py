import torch
from torch.utils.data import DataLoader, Dataset
from torchaudio.datasets import SPEECHCOMMANDS

from src.features import extract_features

COMMANDS = ["yes", "no", "up", "down"]


class CommandDataset(Dataset):
    def __init__(self, subset, mel, config):
        self.base = SPEECHCOMMANDS("data", download=True, subset=subset)
        # get_metadata читает метку без декодирования всей волны.
        self.indices = [
            index for index in range(len(self.base))
            if self.base.get_metadata(index)[2] in COMMANDS
        ]
        if not self.indices:
            raise ValueError(f"В {subset} не найдено выбранных команд")
        self.mel = mel
        self.config = config

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        waveform, sample_rate, label, *_ = self.base[self.indices[index]]
        features = extract_features(waveform, sample_rate, self.mel, self.config)
        return features, COMMANDS.index(label)


def get_loaders(mel, config, batch_size=64):
    loaders = []
    for subset, shuffle in [("training", True), ("validation", False), ("testing", False)]:
        dataset = CommandDataset(subset, mel, config)
        print(subset, len(dataset))
        loaders.append(DataLoader(dataset, batch_size=batch_size, shuffle=shuffle))
    return loaders
