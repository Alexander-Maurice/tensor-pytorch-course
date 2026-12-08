from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.models import ResNet18_Weights
from torchvision.transforms import v2


def get_loaders(batch_size=32):
    weights = ResNet18_Weights.DEFAULT
    base = weights.transforms()
    train_transform = v2.Compose([
        v2.RandomResizedCrop(224),
        v2.RandomHorizontalFlip(),
        v2.ToImage(),
        v2.ToDtype(v2.float32, scale=True),
        v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    train_set = datasets.ImageFolder("data/train", transform=train_transform)
    val_set = datasets.ImageFolder("data/val", transform=base)
    test_set = datasets.ImageFolder("data/test", transform=base)
    assert train_set.class_to_idx == val_set.class_to_idx == test_set.class_to_idx
    loaders = (
        DataLoader(train_set, batch_size=batch_size, shuffle=True),
        DataLoader(val_set, batch_size=batch_size),
        DataLoader(test_set, batch_size=batch_size),
    )
    return loaders, train_set.classes
