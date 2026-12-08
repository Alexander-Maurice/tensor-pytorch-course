import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_loaders(batch_size=64):
    transform = transforms.ToTensor()
    full_train = datasets.FashionMNIST("data", train=True, download=True, transform=transform)
    test_set = datasets.FashionMNIST("data", train=False, download=True, transform=transform)
    train_set, val_set = random_split(
        full_train, [45_000, 15_000], generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=256)
    test_loader = DataLoader(test_set, batch_size=256)
    return train_loader, val_loader, test_loader, full_train.classes
